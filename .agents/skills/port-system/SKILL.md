---
name: port-system
description: Portar un sistema o mecánica original de Slime Rancher desde el código C# descompilado en /reference hacia nuestro ECS SoA en C++23 manteniendo fidelidad matemática 1:1.
---

# Procedimiento para Portar un Sistema de Slime Rancher

1. Busca y lee los archivos C# relevantes dentro de `/reference` (NUNCA modifiques nada en `/reference`).
2. Extrae en un resumen claro todas las constantes numéricas exactas, fórmulas físicas, temporizadores y reglas de estado del juego original.
3. Diseña cómo almacenar esos datos en formato **SoA (Structure of Arrays)** dentro de nuestro ECS en `engine/` sin asignaciones dinámicas (`new`/`malloc`) en el bucle principal.
4. Genera un Implementation Plan para que el usuario lo apruebe antes de escribir el código C++.
5. Al terminar de implementarlo, añade un test unitario o de simulación *headless* para validar que los números coinciden con la fórmula original.
