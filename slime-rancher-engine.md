# Reglas Permanentes del Proyecto: SlimeEngine (Slime Rancher 1:1 Next-Gen)

## 1. Principios Arquitectónicos (Innegociables)
- **Lenguaje y Build**: C++23 estricto, CMake + Ninja, gestión de dependencias con vcpkg.
- **Gráficos**: Vulkan 1.3 moderno (Dynamic Rendering, Bindless Descriptors, Buffer Device Address, VMA). Shaders escritos en HLSL compilados a SPIR-V con `dxc`.
- **Diseño Orientado a Datos (DOD)**: Todo el gameplay y simulación vive en nuestro propio ECS en formato SoA (Structure of Arrays) alineado a 64 bytes con asignadores Arena/Pool. **PROHIBIDO** usar `new`/`delete`/`malloc` o jerarquías OOP pesadas dentro del bucle de simulación.
- **Física Híbrida**: Jolt Physics SOLO para colisiones estáticas del mundo y controlador del jugador. Solver propio en C++/AVX2 (y futuro GPU Compute) para slimes, plorts, comida y Vacpack.
- **Integridad de Referencia**: NUNCA modifiques, muevas ni borres ningún archivo dentro de `/reference`. Es estrictamente de solo lectura.

## 2. Reglas Anti-Errores Gráficos (Fidelidad 1:1)
- **Cero modelos planos ni slimes sin textura**: En Slime Rancher los slimes NO usan una textura plana de cuerpo; usan un shader personalizado con paleta vertical de 3 colores (`TopColor`, `MiddleColor`, `BottomColor`), brillo especular, Fresnel/Rim Lighting, capas separadas para la cara (`SlimeFace` ojos/boca) y submallas separadas para accesorios (orejas, colas, pinchos, alas).
- **Atributos de Malla Obligatorios**: Todo cargador y exportador de mallas DEBE conservar Posición, Normal, Tangente, UV0, UV1 y **Vertex Colors (RGBA)**, aplicando correctamente la conversión de coordenadas de Unity (Left-Handed, UV Y-up) a Vulkan (Right-Handed, UV Y-down) y recalculando/verificando el orden de triángulos (winding order).
- **Terreno**: Soportar Splatmaps RGBA y mapas de normales desde el diseño base.

## 3. Disciplina de Trabajo (Paso a Paso)
- **Plan antes de código**: Antes de editar o crear más de 2 archivos, genera siempre un **Implementation Plan (Artifact)** detallado y espera mi aprobación explícita.
- **Un solo micro-hito a la vez**: NUNCA avances a la siguiente fase ni implementes sistemas futuros sin que yo haya probado visualmente y aprobado el hito actual.
- **Verificación Obligatoria**: Nunca des una tarea por terminada sin:
  1. Compilar limpio con Ninja (0 errores, minimizar warnings).
  2. Compilar todos los shaders HLSL a SPIR-V con `dxc`.
  3. Ejecutar la prueba de humo (`--smoke-test`) verificando **0 errores en las Vulkan Validation Layers**.
- **Memoria del Proyecto**: Al finalizar cada hito validado, actualiza siempre `docs/STATUS.md` con lo completado, decisiones técnicas y el siguiente paso exacto.