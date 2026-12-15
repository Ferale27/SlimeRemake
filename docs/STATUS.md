# SlimeEngine — Estado del Proyecto (`STATUS.md` — Pizarra Viva)

## Fase Actual: Micro-hito G2 ("Casa y Rancho Next-Gen") COMPLETADO

### Logros Verificados en Micro-hito G2 (Core Ultra 7 265K + NVIDIA RTX 3060 12 GB)
1. **Pipeline HDR (`R16G16B16A16_SFLOAT`) + MSAA 4× + GTAO + Bloom Dual-Kawase (`engine/rhi/PostProcess.hpp/.cpp`)**:
   - Renderizado principal en `4× MSAA` HDR con *resolve* en hardware a color `RGBA16F` y profundidad `D32_SFLOAT` (`SAMPLE_ZERO`).
   - **GTAO a media resolución** (`post_gtao.frag.hlsl` + blur bilateral `post_gtao_blur.frag.hlsl`) para sombras de contacto suaves en arbustos, tablones, marcos de ventana y slimes.
   - **Bloom Dual-Kawase de 4 niveles** (`post_bloom_prefilter/down/up.frag.hlsl` con mezcla aditiva) alimentado por emisivos HDR reales (bombilla del porche, disco solar y reflejos de cristal) + composición con *stylized soft-shoulder roll-off* (`post_composite.frag.hlsl`).
2. **Fidelidad 1:1 DXBC de `SR/Actor/Recolor x8` + Relieve Táctil + Arbustos Orgánicos**:
   - Portado instrucción por instrucción el bytecode DXBC original (`SR_Actor_Recolor_x8_dxbc.asm` líneas 635–1089): desempaquetado `DXT5nm` de `nrm_bits`, *Photoshop Overlay* triplanar a 3 frecuencias de `stk_paintmask`, rampa HSV pictórica de 3 etapas, brillo especular por región y `_LightColor0` calibrado a `level3`.
   - Micro-relieve `nrm_bits` reforzado y micro-detalle foliar triplanar en `Color4` (`wRB`) para los arbustos de la jardinera.
3. **Interior 3D con Paralaje Real en Ventanas (`SR/RanchWindow`) + Cielo `SkyboxDyno` + Viento**:
   - Extraídas `window_interior_curtains`, `window_interior_shelf`, `window_interior_blinds` y `window_interior_depth` en `extract_ranch.py` para **Interior Parallax Mapping 3D** en 2 capas dentro de las ventanas de la casa.
   - `sky.frag.hlsl` con colores exactos de `SkyboxDyno` y nubes Perlin 2D sin costuras; animación de viento suave en `ranch_world.vert.hlsl` para matojos de hierba y árboles.
4. **Verificación y Benchmarks (Core Ultra 7 265K + RTX 3060 12 GB)**:
   - 22 shaders `.spv` compilados con `dxc -WX -O3`; **124 texturas Bindless** cargadas.
   - `--test-physics` (9/9 PASS), `--smoke-test --stress-test` + `--phase2-viewer --smoke-test`: **0 errores y 0 warnings** de `VK_LAYER_KHRONOS_validation`.
   - **Pase de Optimización Profunda (CPU + GPU)**:
     - **GPU Timestamp Profiling** por pase (`VulkanContext::writeGpuTimestamp`) integrado en el loop principal.
     - **CPU `SlimeSolver`** (`SlimeSolver.cpp`): grid espacial 2D denso en caché L1 (`48×48`, 18 KB, 3 rangos lineales contiguos sin pointer chasing) + `HeightGrid::sampleHeightOnly` + `fastAtan2` + worker pool persistente (8 hilos, colisiones Jacobi lock-free): **`1.787 ms → 0.233 ms` (7.7× más rápido)** en 5.000 slimes.
     - **GPU Render & Shaders**: Frustum/CSM culling en `RanchWorld` (4 slots indirectos), escritura directa al SSBO de slimes (sin copia staging), CSM `D16_UNORM` + PCF 4-tap hardware + caché de Cascada 2 cada 4 frames, orden Early-Z (`Slime Bodies → Ranch → Skybox → Slime Faces` con `depthWrite=false`), axis-skipping triplanar en `Recolor x8`, skip de base/topper en `upMask` extremo, GTAO 4-dir sin trigonométricas + Blur bilateral 3×3 sin `exp()`, batching de `vkCmdPipelineBarrier2` y Release `/Oi /Ot /GL /LTCG` + `dxc -O3`.
   - **Benchmark Release Final (300 frames, 1280×720, MSAA 4× + HDR + CSM 3×2048² + GTAO + Bloom)**:
     - **250 slimes**: **502.3 FPS → 666.2–672.4 FPS (+33%)** (`GPU Total: 1.962 → 1.458 ms`, `Solver: 0.017–0.020 ms`).
     - **5.000 slimes**: **302.8 FPS → 449.3 FPS (+48.4%)** (`GPU Total: 3.281 → 2.204 ms`, `Solver: 1.787 → 0.233 ms`).

---

## Fase Anterior: Micro-hito G1 (Camino A — Sombras CSM + Triplanar Optimizado + Culling/LOD) COMPLETADO

### Logros Verificados en Micro-hito G1 (Core Ultra 7 265K + NVIDIA RTX 3060 12 GB)
1. **Sombras Direccionales en Tiempo Real — CSM 3 Cascadas (`2048×2048 D32_SFLOAT`)**:
   - `VulkanContext::drawFrame` ampliado con `PrePassCallback` + soporte de pipelines depth-only (`VertexInputKind::PositionOnly` + slope-scaled depth bias) en `Pipeline.cpp`.
   - 3 cascadas estabilizadas con esfera envolvente + *texel snapping* (`[0.1..18m]`, `[18..55m]`, `[55..150m]`), proyectando tanto el Megabuffer del Rancho (`shadow_ranch.vert.hlsl`) como los slimes deformables con *squash* en tiempo real (`shadow_slime.vert.hlsl`, cascadas 0 y 1).
   - Muestreo **PCF 3×3 hardware** (`shadow_common.hlsli`) con *normal-offset bias*, tintado ambiental estilizado en `ranch_world.frag.hlsl` y recepción de sombra suave + **contact AO** en base de slimes (`slime_body_inst.frag.hlsl`, manteniendo intacto `slime_body.frag.hlsl` para `--phase2-viewer`).
2. **Optimización del Shader Triplanar (`engine/shaders/ranch_world.frag.hlsl`)**:
   - Descarte de ejes con `blendW < 0.05` y proyección planar XZ directa para la capa *Topper* en superficies orientadas hacia arriba (`N.y > 0.70`), reduciendo el tráfico de texturas del terreno.
3. **Frustum Culling + Face LOD de Slimes (`engine/scene/RanchScene.cpp`)**:
   - Extracción de los 6 planos del frustum (Gribb-Hartmann) cada frame + empaquetado contiguo `[PinkNear | PinkFar | TabbyNear | TabbyFar]` en `m_scratchArena` (cero allocs).
   - Los 2 pases *PremultipliedAlpha* faciales (boca/ojos) se dibujan únicamente dentro de `45 m`, eliminando el grueso del *overdraw* lejano sin pérdida visual.
4. **Fidelidad 1:1 de Materiales del Rancho (`SR/Actor/Recolor x8` + Madera `_UseMeshUVs`)**:
   - Portada la fórmula exacta DXBC de `SR/Actor/Recolor x8` (`_ColorMask` 8 regiones RGB + `_Color00.._Color71` + `_AmbientOcclusion` en UV1 + `_Override`) en `extract_ranch.py`, `RanchWorld.cpp` y `ranch_world.frag.hlsl` para la Casa del Rancho, Mercado de Plorts, Corrales, Silo y estructuras Tech.
   - Respetados `_UseMeshUVs` y `_TopperCoverage` en materiales Triplanar (`objPlatWood01`, `objWoodKit01`, `objFencing01`), alineando las tablas de madera con `UV0` y eliminando el topper blanco falso.
5. **Verificación y Benchmarks (Core Ultra 7 265K + RTX 3060 12 GB, 5.000 slimes)**:
   - `--test-physics`: **9/9 PASS**.
   - `--smoke-test --stress-test` **Debug y Release**: **0 errores y 0 warnings** de `VK_LAYER_KHRONOS_validation` (15 shaders `.spv` compilados con `dxc -WX`).
   - **Benchmark Release (300 frames, 5.000 slimes)**: **265.6 FPS (baseline sin sombras) → 423.8 FPS (+59.6% con sombras CSM 3×2048² activas)**, `AvgAVX2SolverMs = 1.708 ms`.

---

## Fase Anterior: Fase 3 — Corte Vertical ("El Rancho Real a 1.000 FPS") COMPLETADA

### Logros Verificados en Fase 3
1. **Extractor del Rancho Real (`tools/extract_ranch.py`)**:
   - Extraído `cellRanch_Home` completo desde `level3` (solo lectura): **177 mallas únicas** (`.smesh` v1), **66 materiales**, **138 texturas**, **1.223 instancias** (soportando *Unity Static Batching*), **35.868 vértices / 33.028 triángulos + 204 BoxColliders** en `ranch_colliders.scol` y `heightgrid.bin` (256×256).
2. **Rancho en 1 sola llamada GPU (`engine/world/RanchWorld.cpp` + `ranch_world.vert/frag.hlsl`)**:
   - Megabuffer único de vértices (`277.773` verts) e índices (`215.162` tris) renderizado con **`vkCmdDrawIndexedIndirect`** (1.223 comandos en 1 llamada) y `BindlessHeap` ampliado a 1.024 texturas.
3. **Controlador 1:1 de Beatrix + Jetpack sobre Jolt Physics (`port-system`)**:
   - `PhysicsWorld.cpp` (Jolt 5.7.0 estático + `JPH::CharacterVirtual`) + `PlayerController.cpp` (port 1:1 de `vp_FPController.cs`, `EnergyJetpack.cs` y `WeaponVacuum.cs`).
   - Test *headless* `SlimeEngine.exe --test-physics`: **9/9 aserciones PASS** (precisión `1e-5` contra el C# original).
4. **ECS SoA + Arena + Solver AVX2 + GPU Instancing**:
   - `ArenaAllocator` alineado a 64 bytes (`engine/core/Arena.hpp`, cero `new`/`malloc` en el tick).
   - `SlimeWorldSoA` (`engine/sim/SlimeECS.hpp`) + `SlimeSolver.cpp` (integración AVX2 `__m256`, muelle armónico de *squash*, `HeightGrid` O(1), Spatial Hashing en Arena scratch y cono/disparo/AirBurst del Vacpack).
   - `slime_body_inst.vert.hlsl` & `slime_face_inst.vert.hlsl`: **5.000 slimes** renderizados en **7 draw calls instanciados** con deformación gelatinosa en Vertex Shader que preserva el volumen.
5. **Verificación y Benchmarks (i7-4790 + GTX 960 4 GB)**:
   - `build-verify` **Debug**: Ninja + `dxc -WX` (12 shaders `.spv`), `--smoke-test --stress-test` (5.000 slimes): **0 errores y 0 warnings de `VK_LAYER_KHRONOS_validation`**.
   - `build-verify` **Release**: `--smoke-test --stress-test` (5.000 slimes): **0 errores y 0 warnings de `VK_LAYER_KHRONOS_validation`**.
   - **Benchmark Release (5.000 slimes simultáneos en el Rancho real, GTX 960)**: **186.5 FPS de media**, **Solver AVX2 = 3.073 ms/frame** (10.419 frames continuos).
   - **Corrección Right-Handed (`GLM_FORCE_LEFT_HANDED` eliminado + winding `CCW` + controles FPS)**: restaurado el espacio Right-Handed real en GLM, controles `WASD`/ratón sin inversión, `--frames N` en CLI y verificación visual completa con 0 errores/warnings de validación.

---

## Pizarra — Próximos Pasos Exactos (Post-`/compact`)

### Siguiente Hito Inmediato: Fase 4 — Fábrica de Portado 1:1 (Juego Completo)
Ir subsistema por subsistema usando estrictamente la skill `port-system` + `build-verify` + `visual-check`:
1. **Slime AI & Comportamientos Reales** (`SlimeEmotions`, hambre, agitación, búsqueda de comida, comer y generar **Plorts** en nuestro ECS SoA).
2. **Estructuras Interactivas del Rancho (`Plot` / Construcciones)**:
   - **Corrales** (muros, Red de Aire / *AirNet*, Caja de Música, Colector de Plorts).
   - **Jardines** (cultivo de frutas/verduras: Pogofruit, Carrot, Cuberry, Mint Mango).
   - **Gallineros** (Hen Hens, Roostros, Chicks).
   - **Mercado de Plorts** (economía dinámica diaria de precios desde `PlortEconomyDirector.cs`) y **Silos**.
3. **Sistema de Largos y Todos los Biomas / Slimes**:
   - Combinación genética de Largos (`SlimeAppearance.CombineAppearances`), todos los tipos de slimes del juego (Roca, Fósforo, Miel, Boom, Rad, Cristal, Cazador, Cuántico, Derviche, Mosaico, Enredadera, Dorado, Suertudo, Alquitrán/Tarr).
   - Streaming de biomas sin cortes (`cellReef`, `cellMoss`, `cellQuar`, `cellDesert`, `cellRuins`) en hilos secundarios con carga asíncrona en Vulkan.
4. **HUD / UI, Audio y Guardado**:
   - Integrar **RmlUi** (o UI propia en Vulkan) para barra de Vacpack, energía/vida, reloj del día, Newbucks y **Slimepedia**.
   - Integrar **miniaudio** (ya en `vcpkg.json`) para sonidos del Vacpack, Jetpack, slimes y música del Rancho.
   - Sistema de guardado binario determinista.

### Horizonte Final: Fase 5 — "Modo Dios" (Sin Límites)
- Física **Soft-Body XPBD en GPU** (Compute Shaders en Vulkan) para slimes de gelatina deformable real.
- Iluminación avanzada / Ray Tracing por Compute Shaders (compatible GTX 960) + backend opcional `VK_KHR_ray_tracing_pipeline` para cáusticas y luz real de Slimes Fósforo/Mosaico.
- Vacpack con simulación de fluidos Navier-Stokes y multijugador determinista.

---

## Historial de Fases Anteriores
- **Fase 0**: Entorno (`MSVC 2022`, `Vulkan SDK 1.4.363`, `vcpkg`, `Ninja`), esqueleto del motor y ventana SDL3 + Vulkan 1.3 (`build-verify` limpio). — **APROBADA**
- **Fase 1**: Descompilación de `/reference` (2.294 `.cs`, solo lectura), extractor `.smesh` v1, desensamblado DXBC y captura en vivo RenderDoc (`ranch_slimes.rdc`) documentados en `docs/SHADER_FORMULAS.md`. — **APROBADA**
- **Fase 2**: Hito visual *"El Reto del Slime Perfecto"* (Slime Rosa + Slime Atigrado + terreno/roca del Rancho con `visual-check`, accesible con `--phase2-viewer`). — **APROBADA**
