# SlimeEngine — Estado del Proyecto (`STATUS.md` — Pizarra Viva)

## Fase Actual: Fase 3 — Corte Vertical ("El Rancho Real a 1.000 FPS") COMPLETADA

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
