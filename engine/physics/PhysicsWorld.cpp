#include <Jolt/Jolt.h> // MUST BE FIRST Jolt include

#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include "physics/PhysicsWorld.hpp"
#include "core/Log.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

namespace slime {

namespace {

namespace Layers {
    static constexpr JPH::ObjectLayer NON_MOVING = 0;
    static constexpr JPH::ObjectLayer MOVING     = 1;
    static constexpr JPH::uint        NUM_LAYERS = 2;
} // namespace Layers

namespace BroadPhaseLayers {
    static constexpr JPH::BroadPhaseLayer NON_MOVING(0);
    static constexpr JPH::BroadPhaseLayer MOVING(1);
    static constexpr JPH::uint            NUM_LAYERS = 2;
} // namespace BroadPhaseLayers

class BPLayerInterfaceImpl final : public JPH::BroadPhaseLayerInterface {
public:
    BPLayerInterfaceImpl() {
        m_objectToBroadPhase[Layers::NON_MOVING] = BroadPhaseLayers::NON_MOVING;
        m_objectToBroadPhase[Layers::MOVING]     = BroadPhaseLayers::MOVING;
    }

    JPH::uint GetNumBroadPhaseLayers() const override { return BroadPhaseLayers::NUM_LAYERS; }

    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer inLayer) const override {
        return m_objectToBroadPhase[inLayer];
    }

#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer inLayer) const override {
        switch (static_cast<JPH::BroadPhaseLayer::Type>(inLayer)) {
            case 0: return "NON_MOVING";
            case 1: return "MOVING";
            default: return "INVALID";
        }
    }
#endif

private:
    JPH::BroadPhaseLayer m_objectToBroadPhase[Layers::NUM_LAYERS];
};

class ObjectVsBroadPhaseLayerFilterImpl final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inLayer1, JPH::BroadPhaseLayer inLayer2) const override {
        switch (inLayer1) {
            case Layers::NON_MOVING: return inLayer2 == BroadPhaseLayers::MOVING;
            case Layers::MOVING:     return true;
            default:                 return false;
        }
    }
};

class ObjectLayerPairFilterImpl final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inObject1, JPH::ObjectLayer inObject2) const override {
        switch (inObject1) {
            case Layers::NON_MOVING: return inObject2 == Layers::MOVING;
            case Layers::MOVING:     return true;
            default:                 return false;
        }
    }
};

#pragma pack(push, 1)
struct ScolHeader {
    char magic[4];
    u32  version;
    u32  vertexCount;
    u32  triCount;
    u32  boxCount;
    f32  spawn[3];
    f32  boundsMin[3];
    f32  boundsMax[3];
};
struct ScolBox {
    f32 center[3];
    f32 halfExtents[3];
    f32 quat[4];
};
#pragma pack(pop)
static_assert(sizeof(ScolHeader) == 56);
static_assert(sizeof(ScolBox) == 40);

constexpr f32 PLAYER_CAPSULE_RADIUS      = 0.42f;
constexpr f32 PLAYER_CAPSULE_HALF_HEIGHT = 0.50f;
constexpr f32 PLAYER_EYE_HEIGHT          = 1.55f;

} // namespace

struct PhysicsWorld::Impl {
    std::unique_ptr<JPH::TempAllocatorImpl>      tempAllocator;
    std::unique_ptr<JPH::JobSystemThreadPool>    jobSystem;
    BPLayerInterfaceImpl                         bpLayerInterface;
    ObjectVsBroadPhaseLayerFilterImpl            objVsBpFilter;
    ObjectLayerPairFilterImpl                    objPairFilter;
    std::unique_ptr<JPH::PhysicsSystem>          physicsSystem;
    JPH::Ref<JPH::CharacterVirtual>              character;
    bool                                         initialized = false;
};

PhysicsWorld::PhysicsWorld() : m_impl(std::make_unique<Impl>()) {}
PhysicsWorld::~PhysicsWorld() { shutdown(); }

bool PhysicsWorld::init(const std::filesystem::path& scolPath, const glm::vec3& initialSpawn) {
    shutdown();

    JPH::RegisterDefaultAllocator();
    JPH::Factory::sInstance = new JPH::Factory();
    JPH::RegisterTypes();

    m_impl->tempAllocator = std::make_unique<JPH::TempAllocatorImpl>(2u * 1024u * 1024u);
    m_impl->jobSystem     = std::make_unique<JPH::JobSystemThreadPool>(JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, 1);

    m_impl->physicsSystem = std::make_unique<JPH::PhysicsSystem>();
    m_impl->physicsSystem->Init(
        4096, // maxBodies
        0,    // numBodyMutexes
        4096, // maxBodyPairs
        2048, // maxContactConstraints
        m_impl->bpLayerInterface,
        m_impl->objVsBpFilter,
        m_impl->objPairFilter
    );
    m_impl->physicsSystem->SetGravity(JPH::Vec3(0.0f, -19.6f, 0.0f));

    JPH::BodyInterface& bodyIfc = m_impl->physicsSystem->GetBodyInterface();

    // Load static Ranch colliders (.scol)
    std::ifstream f(scolPath, std::ios::binary);
    if (!f.is_open()) {
        log::error("PhysicsWorld: failed to open '{}'", scolPath.string());
        shutdown();
        return false;
    }

    ScolHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f.good() || std::memcmp(hdr.magic, "SCOL", 4) != 0 || hdr.version != 1) {
        log::error("PhysicsWorld: invalid .scol header in '{}'", scolPath.string());
        shutdown();
        return false;
    }

    std::vector<f32>     rawVerts(hdr.vertexCount * 3u);
    std::vector<u32>     rawTris(hdr.triCount * 3u);
    std::vector<ScolBox> rawBoxes(hdr.boxCount);

    if (hdr.vertexCount > 0) {
        f.read(reinterpret_cast<char*>(rawVerts.data()), static_cast<std::streamsize>(rawVerts.size() * sizeof(f32)));
    }
    if (hdr.triCount > 0) {
        f.read(reinterpret_cast<char*>(rawTris.data()), static_cast<std::streamsize>(rawTris.size() * sizeof(u32)));
    }
    if (hdr.boxCount > 0) {
        f.read(reinterpret_cast<char*>(rawBoxes.data()), static_cast<std::streamsize>(rawBoxes.size() * sizeof(ScolBox)));
    }
    if (!f.good()) {
        log::error("PhysicsWorld: truncated .scol payload in '{}'", scolPath.string());
        shutdown();
        return false;
    }

    // Build Jolt MeshShape for all Ranch static terrain/structures
    if (hdr.triCount > 0) {
        JPH::VertexList vList;
        vList.reserve(hdr.vertexCount);
        for (u32 i = 0; i < hdr.vertexCount; ++i) {
            vList.push_back(JPH::Float3(rawVerts[i * 3 + 0], rawVerts[i * 3 + 1], rawVerts[i * 3 + 2]));
        }

        JPH::IndexedTriangleList tList;
        tList.reserve(hdr.triCount);
        for (u32 i = 0; i < hdr.triCount; ++i) {
            const u32 i0 = rawTris[i * 3 + 0];
            const u32 i1 = rawTris[i * 3 + 1];
            const u32 i2 = rawTris[i * 3 + 2];
            if (i0 < hdr.vertexCount && i1 < hdr.vertexCount && i2 < hdr.vertexCount) {
                tList.push_back(JPH::IndexedTriangle(i0, i1, i2));
            }
        }

        JPH::MeshShapeSettings meshSettings(std::move(vList), std::move(tList));
        auto meshRes = meshSettings.Create();
        if (meshRes.IsValid()) {
            JPH::BodyCreationSettings bcs(meshRes.Get(), JPH::RVec3::sZero(), JPH::Quat::sIdentity(),
                                          JPH::EMotionType::Static, Layers::NON_MOVING);
            bodyIfc.CreateAndAddBody(bcs, JPH::EActivation::DontActivate);
        } else {
            log::warn("PhysicsWorld: MeshShape creation warning: {}", meshRes.GetError().c_str());
        }
    }

    // Build Jolt static BoxShapes (courtyard slabs, walls, fences)
    u32 boxesAdded = 0;
    for (const auto& b : rawBoxes) {
        const f32 hx = std::max(0.02f, b.halfExtents[0]);
        const f32 hy = std::max(0.02f, b.halfExtents[1]);
        const f32 hz = std::max(0.02f, b.halfExtents[2]);
        JPH::Quat q(b.quat[0], b.quat[1], b.quat[2], b.quat[3]);
        if (q.LengthSq() < 1e-6f) q = JPH::Quat::sIdentity();
        else q = q.Normalized();

        JPH::BoxShapeSettings boxSettings(JPH::Vec3(hx, hy, hz));
        auto boxRes = boxSettings.Create();
        if (boxRes.IsValid()) {
            JPH::BodyCreationSettings bcs(boxRes.Get(), JPH::RVec3(b.center[0], b.center[1], b.center[2]),
                                          q, JPH::EMotionType::Static, Layers::NON_MOVING);
            bodyIfc.CreateAndAddBody(bcs, JPH::EActivation::DontActivate);
            ++boxesAdded;
        }
    }

    // Safety floor plane below the Ranch so player can never fall into an infinite void
    {
        JPH::BoxShapeSettings floorSettings(JPH::Vec3(250.0f, 1.0f, 250.0f));
        auto floorRes = floorSettings.Create();
        if (floorRes.IsValid()) {
            JPH::BodyCreationSettings bcs(floorRes.Get(), JPH::RVec3(0.0f, -15.0f, 0.0f),
                                          JPH::Quat::sIdentity(), JPH::EMotionType::Static, Layers::NON_MOVING);
            bodyIfc.CreateAndAddBody(bcs, JPH::EActivation::DontActivate);
        }
    }

    m_impl->physicsSystem->OptimizeBroadPhase();

    // Create Beatrix JPH::CharacterVirtual (Capsule anchored at feet y = 0)
    auto capsule = new JPH::CapsuleShape(PLAYER_CAPSULE_HALF_HEIGHT, PLAYER_CAPSULE_RADIUS);
    JPH::RotatedTranslatedShapeSettings standShapeSettings(
        JPH::Vec3(0.0f, PLAYER_CAPSULE_HALF_HEIGHT + PLAYER_CAPSULE_RADIUS, 0.0f),
        JPH::Quat::sIdentity(),
        capsule
    );
    auto standShape = standShapeSettings.Create().Get();

    JPH::CharacterVirtualSettings charSettings;
    charSettings.mShape          = standShape;
    charSettings.mMaxSlopeAngle  = JPH::DegreesToRadians(45.0f);
    charSettings.mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -PLAYER_CAPSULE_RADIUS);
    charSettings.mBackFaceMode   = JPH::EBackFaceMode::CollideWithBackFaces;

    m_impl->character = new JPH::CharacterVirtual(
        &charSettings,
        JPH::RVec3(initialSpawn.x, initialSpawn.y, initialSpawn.z),
        JPH::Quat::sIdentity(),
        0,
        m_impl->physicsSystem.get()
    );

    m_impl->initialized = true;
    log::info("Jolt Physics initialized: static Ranch ({} tris, {} boxes) + Beatrix CharacterVirtual",
              hdr.triCount, boxesAdded);
    return true;
}

void PhysicsWorld::resetPlayer(const glm::vec3& pos) {
    if (!m_impl->initialized || !m_impl->character) return;
    m_impl->character->SetPosition(JPH::RVec3(pos.x, pos.y, pos.z));
    m_impl->character->SetLinearVelocity(JPH::Vec3::sZero());
}

CharacterMoveResult PhysicsWorld::movePlayer(const glm::vec3& desiredVelocity, f32 dt) {
    CharacterMoveResult out{};
    if (!m_impl->initialized || !m_impl->character) return out;

    const JPH::RVec3 prevPos = m_impl->character->GetPosition();
    m_impl->character->SetLinearVelocity(JPH::Vec3(desiredVelocity.x, desiredVelocity.y, desiredVelocity.z));

    JPH::CharacterVirtual::ExtendedUpdateSettings updateSettings;
    updateSettings.mStickToFloorStepDown = (desiredVelocity.y <= 0.05f) ? JPH::Vec3(0.0f, -0.35f, 0.0f) : JPH::Vec3::sZero();
    updateSettings.mWalkStairsStepUp     = JPH::Vec3(0.0f, 0.45f, 0.0f);

    const auto bpFilter  = m_impl->physicsSystem->GetDefaultBroadPhaseLayerFilter(Layers::MOVING);
    const auto objFilter = m_impl->physicsSystem->GetDefaultLayerFilter(Layers::MOVING);
    const JPH::BodyFilter  bodyFilter;
    const JPH::ShapeFilter shapeFilter;

    m_impl->character->ExtendedUpdate(
        dt,
        JPH::Vec3::sZero(), // Gravity is already integrated by PlayerController 1:1
        updateSettings,
        bpFilter,
        objFilter,
        bodyFilter,
        shapeFilter,
        *m_impl->tempAllocator
    );

    const JPH::RVec3 newPos = m_impl->character->GetPosition();
    out.feetPos = {
        static_cast<f32>(newPos.GetX()),
        static_cast<f32>(newPos.GetY()),
        static_cast<f32>(newPos.GetZ()),
    };
    const f32 invDt = (dt > 1e-6f) ? (1.0f / dt) : 0.0f;
    out.actualVel = {
        static_cast<f32>(newPos.GetX() - prevPos.GetX()) * invDt,
        static_cast<f32>(newPos.GetY() - prevPos.GetY()) * invDt,
        static_cast<f32>(newPos.GetZ() - prevPos.GetZ()) * invDt,
    };

    const auto gs = m_impl->character->GetGroundState();
    out.grounded = (gs == JPH::CharacterBase::EGroundState::OnGround ||
                    gs == JPH::CharacterBase::EGroundState::OnSteepGround);
    const JPH::Vec3 gn = m_impl->character->GetGroundNormal();
    out.groundNormal = {gn.GetX(), gn.GetY(), gn.GetZ()};
    const f32 ny = std::clamp(gn.GetY(), -1.0f, 1.0f);
    out.groundAngle = std::acos(ny) * (180.0f / 3.14159265f);
    out.headContact = (desiredVelocity.y > 0.5f && out.actualVel.y < desiredVelocity.y * 0.25f);
    return out;
}

glm::vec3 PhysicsWorld::playerFeetPosition() const {
    if (!m_impl->initialized || !m_impl->character) return {0.0f, 0.0f, 0.0f};
    const JPH::RVec3 p = m_impl->character->GetPosition();
    return {static_cast<f32>(p.GetX()), static_cast<f32>(p.GetY()), static_cast<f32>(p.GetZ())};
}

glm::vec3 PhysicsWorld::playerEyePosition() const {
    return playerFeetPosition() + glm::vec3(0.0f, PLAYER_EYE_HEIGHT, 0.0f);
}

bool PhysicsWorld::raycastStatic(
    const glm::vec3& origin,
    const glm::vec3& dir,
    f32              maxDist,
    glm::vec3&       outHitPoint,
    glm::vec3&       outHitNormal
) const {
    if (!m_impl || !m_impl->initialized || !m_impl->physicsSystem || maxDist <= 1e-4f) {
        return false;
    }

    const JPH::RRayCast ray(
        JPH::RVec3(origin.x, origin.y, origin.z),
        JPH::Vec3(dir.x * maxDist, dir.y * maxDist, dir.z * maxDist)
    );
    JPH::RayCastResult hit;

    const auto bpFilter  = m_impl->physicsSystem->GetDefaultBroadPhaseLayerFilter(Layers::MOVING);
    const auto objFilter = m_impl->physicsSystem->GetDefaultLayerFilter(Layers::MOVING);

    if (!m_impl->physicsSystem->GetNarrowPhaseQuery().CastRay(ray, hit, bpFilter, objFilter)) {
        return false;
    }

    const JPH::RVec3 hitPos = ray.GetPointOnRay(hit.mFraction);
    outHitPoint = {
        static_cast<f32>(hitPos.GetX()),
        static_cast<f32>(hitPos.GetY()),
        static_cast<f32>(hitPos.GetZ()),
    };

    outHitNormal = {-dir.x, -dir.y, -dir.z};
    JPH::BodyLockRead lock(m_impl->physicsSystem->GetBodyLockInterface(), hit.mBodyID);
    if (lock.Succeeded()) {
        const JPH::Vec3 n = lock.GetBody().GetWorldSpaceSurfaceNormal(hit.mSubShapeID2, hitPos);
        outHitNormal = {n.GetX(), n.GetY(), n.GetZ()};
    }
    return true;
}

void PhysicsWorld::shutdown() {
    if (!m_impl) return;
    m_impl->character = nullptr;
    m_impl->physicsSystem.reset();
    m_impl->jobSystem.reset();
    m_impl->tempAllocator.reset();
    if (JPH::Factory::sInstance != nullptr) {
        JPH::UnregisterTypes();
        delete JPH::Factory::sInstance;
        JPH::Factory::sInstance = nullptr;
    }
    m_impl->initialized = false;
}

} // namespace slime
