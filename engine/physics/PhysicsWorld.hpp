#pragma once

#include "core/Types.hpp"

#include <filesystem>
#include <memory>

#include <glm/vec3.hpp>

namespace slime {

struct CharacterMoveResult {
    glm::vec3 feetPos{0.0f};
    glm::vec3 actualVel{0.0f};
    glm::vec3 groundNormal{0.0f, 1.0f, 0.0f};
    bool      grounded    = false;
    bool      headContact = false;
    f32       groundAngle = 0.0f;
};

class PhysicsWorld {
public:
    PhysicsWorld();
    ~PhysicsWorld();

    PhysicsWorld(const PhysicsWorld&)            = delete;
    PhysicsWorld& operator=(const PhysicsWorld&) = delete;

    [[nodiscard]] bool init(const std::filesystem::path& scolPath, const glm::vec3& initialSpawn);
    void shutdown();

    void resetPlayer(const glm::vec3& pos);

    [[nodiscard]] CharacterMoveResult movePlayer(const glm::vec3& desiredVelocity, f32 dt);

    [[nodiscard]] glm::vec3 playerFeetPosition() const;
    [[nodiscard]] glm::vec3 playerEyePosition() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace slime
