# SlimeEngine — Arquitectura Técnica

## 1. Visión y Objetivos
**SlimeEngine** es un motor propio en **C++23 + Vulkan 1.3** diseñado específicamente para ejecutar una recreación **1:1 (y superior)** de *Slime Rancher* usando los assets y datos exactos extraídos de la copia legal local del usuario, eliminando las limitaciones de Unity (OOP, GC, PhysX monolítico, tirones de streaming).

---

## 2. Pilares Arquitectónicos (Innegociables)

### Lenguaje, Compilación y Dependencias
- **Estándar**: C++23 estricto (`MSVC` / `CMake` + `Ninja` + `vcpkg` en modo manifiesto).
- **Dependencias base**:
  - `SDL3`: ventana, entrada, superficie Vulkan.
  - `Vulkan 1.3` + `VMA (VulkanMemoryAllocator)`: gráficos y gestión de memoria GPU.
  - `GLM`: álgebra lineal configurada para Vulkan (`GLM_FORCE_RADIANS`, `GLM_FORCE_DEPTH_ZERO_TO_ONE`, sistema Right-Handed).
  - `Jolt Physics`: exclusivamente para geometría estática del mundo y controlador del jugador (Beatrix + Jetpack).
  - `miniaudio`: subsistema de audio.

### Gráficos — Vulkan 1.3 Moderno
- **Dynamic Rendering** (`vkCmdBeginRendering` / `vkCmdEndRendering`): sin `VkRenderPass` ni `VkFramebuffer` heredados.
- **Synchronization2** (`vkCmdPipelineBarrier2`, `vkQueueSubmit2`).
- **Bindless Descriptors** (`descriptorIndexing`, `runtimeDescriptorArray`, `descriptorBindingPartiallyBound`, `shaderSampledImageArrayNonUniformIndexing`).
- **Buffer Device Address (BDA)** para acceso directo a buffers desde shaders y futuro GPU-driven rendering (Multi-Draw Indirect).
- **Shaders en HLSL** compilados a **SPIR-V 1.6 (Vulkan 1.3)** mediante `dxc`.
- **Validación estricta**: `VK_LAYER_KHRONOS_validation` + `VK_EXT_debug_utils` con tolerancia **cero** a errores y warnings en `--smoke-test`.

### Diseño Orientado a Datos (DOD) y Memoria
- **ECS propio en formato SoA (Structure of Arrays)** alineado a 64 bytes (línea de caché) para slimes, plorts, comida, proyectiles y vegetación.
- **Asignadores Arena y Pool** preasignados: **prohibido** usar `new`/`delete`/`malloc` dentro del bucle de simulación.
- **Física Híbrida**:
  - Jolt Physics: colisiones estáticas del terreno/estructuras y controlador de Beatrix.
  - Solver propio en C++23 + **AVX2** con Spatial Hashing (y futuro Compute GPU) para decenas de miles de slimes, plorts, comida y fuerzas del Vacpack.

---

## 3. Contrato de Fidelidad Visual 1:1 (Unity → Vulkan)

### Conversión de Coordenadas y Mallas
Todo exportador y cargador de mallas (`tools/` y `engine/`) debe respetar estrictamente:
- **Sistema de coordenadas**: Unity es **Left-Handed (Y-up, +Z adelante)**; Vulkan/SlimeEngine es **Right-Handed (Y-up, -Z adelante)**.
  - Posiciones, normales y tangentes deben convertirse de forma coherente y verificada (inversión de eje y signo de handedness en `tangent.w`), invirtiendo el *winding order* de triángulos cuando la reflexión cambie la orientación.
- **Coordenadas UV**: Unity usa origen abajo-izquierda (Y-up); Vulkan usa origen arriba-izquierda (Y-down) → `v_vulkan = 1.0 - v_unity`.
- **Atributos de vértice obligatorios**:
  1. Posición (`float3`)
  2. Normal (`float3`)
  3. Tangente (`float4` con handedness en `w`)
  4. `UV0` y `UV1` (`float2`)
  5. **Vertex Colors RGBA** (`float4` / `unorm8x4`) — críticos para el sombreado del mundo y vegetación de Slime Rancher.

### Anatomía Real de un Slime
- **Sin texturas planas de cuerpo**: el cuerpo usa un shader procedural con degradado vertical de 3 colores (`TopColor`, `MiddleColor`, `BottomColor`), brillo especular gelatinoso y Fresnel / Rim Lighting.
- **Capa facial independiente (`SlimeFace`)**: proyección/capas separadas de ojos y boca según estado emocional.
- **Submallas de accesorios**: orejas (Atigrado), colas, pinchos (Roca), alas (Fósforo), etc.
- **Terreno**: soporte nativo para **Splatmaps RGBA** y mapas de normales + iluminación hemisférica y solar.

---

## 4. Integridad de Referencia
- `/reference` es **estrictamente de solo lectura** (código C# descompilado de la copia legal del usuario).
- Ni `/reference` ni `/assets_cooked` se suben jamás al control de versiones (`.gitignore`).

---

## 5. Hardware de Referencia Detectado
- **CPU**: Intel Core i7-4790 (4C/8T, AVX2 + FMA) — 16 GB RAM.
- **GPU**: NVIDIA GeForce GTX 960 (4 GB VRAM, Driver 582.66, Vulkan 1.4.312).
  - Soporta el 100% de las características Vulkan 1.3 requeridas (`dynamicRendering`, `synchronization2`, `bufferDeviceAddress`, `descriptorIndexing`).
  - Para la Fase 5 (*Modo Dios*), los efectos de Ray Tracing/Path Tracing contemplarán un backend basado en Compute Shaders (compatible con Maxwell/GTX 960) junto a soporte opcional de hardware RT (`VK_KHR_ray_tracing_pipeline`) en GPUs RTX.
