---
name: visual-check
description: Analizar y corregir diferencias visuales o de shaders comparando capturas del Slime Rancher original contra capturas de nuestro motor SlimeEngine.
---

# Procedimiento de Verificación Visual 1:1

1. Observa cuidadosamente la captura del Slime Rancher original frente a la captura de SlimeEngine proporcionada por el usuario.
2. Revisa de forma sistemática estos 6 puntos antes de proponer cambios:
   - Conversión de ejes/normales (Unity Left-Handed a Vulkan Right-Handed) y orientación de UVs.
   - Presencia y mezcla correcta de Vertex Colors (RGBA).
   - Paleta vertical de 3 colores del slime (`TopColor`, `MiddleColor`, `BottomColor`).
   - Intensidad y color del Fresnel / Rim Lighting y brillo especular gelatinoso.
   - Posición, escala y recorte alfa de la capa facial (`SlimeFace`).
   - Iluminación ambiental hemisférica (cielo/suelo) y dirección del sol.
3. Explica al usuario qué diferencias exactas detectas y aplica ajustes precisos en el shader HLSL correspondiente.
4. Compila los shaders con `dxc` y pide al usuario una nueva captura para confirmar la mejora.
