# Fórmulas Exactas de Shaders — SlimeEngine (Fase 1)

Este documento recopila las fórmulas matemáticas **1:1 reales** obtenidas mediante desensamblado directo del bytecode DXBC (`D3DDisassemble` vía `d3dcompiler_47.dll`) de los shaders originales de *Slime Rancher* (Unity `2019.4.29f1`), junto con los parámetros exactos extraídos de los materiales de **Slime Rosa**, **Slime Atigrado** y **Terreno/Roca del Rancho**.

> [!NOTE]
> Estas fórmulas se verificarán adicionalmente frente a la captura en vivo de **1 fotograma en RenderDoc** (`assets_cooked/phase1/captures/ranch_slimes.rdc`) para fijar los uniformes en tiempo real del Rancho (dirección/color del sol `_LightColor0`, exposición/tonemapping y ambiente hemisférico).

---

## 0. Convención de Coordenadas (Unity → Vulkan)

En los `.smesh` cocinados (`tools/cook_common.py`):
- **Posición**: `(x, y, z)_vulkan = (x, y, -z)_unity`
- **Normal**: `(nx, ny, nz)_vulkan = normalize(nx, ny, -nz)_unity`
- **Tangente**: `(tx, ty, tz, tw)_vulkan = (normalize(tx, ty, -tz), -tw)_unity`
- **UV0 / UV1**: `(u, v)_vulkan = (u, 1.0 - v)_unity`
  - **Importante en shaders de Slime**: las fórmulas DXBC originales usan `uv_unity = float2(uv.x, 1.0 - uv.y)` (donde `v=1` está arriba y `v=0` abajo). Al portar a HLSL/Vulkan debemos convertir `float2 uv_u = float2(uv0.x, 1.0 - uv0.y);` al evaluar el gradiente vertical/radial, o mantener las texturas con la orientación estándar Vulkan (origen arriba-izquierda).

---

## 1. Shader de Cuerpo de Slime (`SR/AMP/Slime/Body/Default`)

Usado por **Slime Rosa** (`slimePinkBase`, `resources.assets` pid=189).
Fuente verificada: `SR_AMP_Slime_Body_Default_dxbc.asm` (`ps_4_0` ForwardBase, instrucciones líneas 37–115).

### Parámetros Exactos de `slimePinkBase`
| Propiedad | Valor sRGB / Float | Valor Lineal (RGBA) |
| :--- | :--- | :--- |
| `_TopColor` | `(1.0000, 0.4275, 0.6510, 1.0)` | `(1.0000, 0.1529, 0.3813, 1.0)` |
| `_MiddleColor` | `(1.0000, 0.2353, 0.3137, 1.0)` | `(1.0000, 0.0452, 0.0802, 1.0)` |
| `_BottomColor` | `(0.4196, 0.0000, 0.2706, 1.0)` | `(0.1470, 0.0000, 0.0595, 1.0)` |
| `_Gloss` | `1.2` | — |
| `_GlossPower` | `0.452` | — |
| `_LightingUVContribution` | `1.0` | — |
| `_LightingUVHorizontalAdjust` | `0.0` | — |
| `_BodyLightingContribution` | `1.0` | — |

### Fórmula Matemática Exacta (HLSL)
```hlsl
// Inputs:
//   uv_u  = float2(uv0.x, 1.0 - uv0.y)   // UV en convención Unity Y-up
//   N     = normalize(worldNormal)
//   V     = normalize(cameraPos - worldPos)
//   lightCol = _LightColor0.rgb          // Color de luz principal en espacio lineal

// 1. Gradiente UV (vertical mezclado con radial según _LightingUVHorizontalAdjust)
float radDist = length(uv_u - float2(0.5, 0.0));
float radGrad = smoothstep(0.25, 1.0, radDist);
float uvGrad  = lerp(uv_u.y, radGrad, _LightingUVHorizontalAdjust);

// 2. Mezcla tipo Overlay entre gradiente UV escalado y Normal.y de mundo
float uvDelta  = (uvGrad - 0.5) * _LightingUVContribution;
float uvScaled = uvDelta + 0.5;
float nrmY     = saturate((N.y + 1.0) * 0.75 - 0.5);

float baseOverlay = (uvScaled > 0.5)
    ? saturate(1.0 - (1.0 - 2.0 * uvDelta) * (1.0 - nrmY))
    : saturate((2.0 * uvScaled) * nrmY);

float shade = baseOverlay * 0.85;

// 3. Fresnel Rim (suaviza e ilumina los bordes de la gelatina)
float NdotV   = dot(N, V);
float fresnel = (1.0 - NdotV) * (1.0 - NdotV);
shade += fresnel;

// 4. Brillo Especular Gelatinoso Cenital (Half-vector con cenit +Y)
float3 H       = normalize(V + float3(0.0, 1.0, 0.0));
float  nh      = saturate((dot(N, H) + 1.0) * 0.5);
float  specExp = exp2(_GlossPower * 16.0 - 1.0);
float  s       = pow(max(nh, 1e-5), specExp);
float  gloss   = (s * s * s) * _Gloss;

// 5. Combinación final del parámetro de rampa
shade = saturate(shade + gloss * 0.625 + 0.15);
shade = lerp(1.0 - NdotV, shade, _BodyLightingContribution);

// 6. Rampa Cuadrática de 3 Colores (_BottomColor -> _MiddleColor -> _TopColor)
//    (El alfa de cada color permite mezclar con 2*lightCol si alpha < 1; aquí alpha = 1)
float3 twoLight = 2.0 * lightCol;
float3 cTop = lerp(twoLight, _TopColor.rgb,    _TopColor.a);
float3 cMid = lerp(twoLight, _MiddleColor.rgb, _MiddleColor.a);
float3 cBot = lerp(twoLight, _BottomColor.rgb, _BottomColor.a);

float  upperWeight = saturate(shade * 2.0 - 1.0);
float3 lowerMix    = lerp(cBot, cMid, shade);
float3 upperMix    = lerp(cMid, cTop, shade);
float3 rampColor   = lerp(lowerMix, upperMix, upperWeight);

// 7. Mezcla final: 80% gelatina luminosa + brillo especular, 20% modulación por luz
float3 brightTerm = rampColor + gloss * 0.625;
float3 litTerm    = rampColor * twoLight;
float3 finalRgb   = lerp(litTerm, brightTerm, 0.80);
```

---

## 2. Shader de Cuerpo Rayado (`SR/AMP/Slime/Body/Stripe`)

Usado por **Slime Atigrado** (`slimeTabbyBase`, `resources.assets` pid=260), aplicado tanto a `body.smesh` (`slime_default`) como a `ears_and_tail.smesh` (`ears_n_tail_LOD0`).
Fuente verificada: `SR_AMP_Slime_Body_Stripe_dxbc.asm` (`ps_4_0` ForwardBase, líneas 159–256).

### Parámetros Exactos de `slimeTabbyBase`
| Propiedad | Valor sRGB / Float | Valor Lineal (RGBA) |
| :--- | :--- | :--- |
| `_TopColor` | `(0.8157, 0.7961, 0.7490, 1.0)` | `(0.6308, 0.5972, 0.5210, 1.0)` |
| `_MiddleColor` | `(0.5686, 0.5373, 0.4980, 1.0)` | `(0.2831, 0.2502, 0.2122, 1.0)` |
| `_BottomColor` | `(0.2000, 0.2353, 0.2549, 1.0)` | `(0.0331, 0.0452, 0.0529, 1.0)` |
| `_Gloss` / `_GlossPower` | `1.2` / `0.452` | — |
| `_StripeTexture` | `textures/body_stripes.png` (Linear, 256×256) | — |
| `_StripeRemap1` | `(0.0, 1.0, 0.0, 1.0)` (minIn, maxIn, minOut, maxOut) | — |

### Diferencia Matemática Exacta respecto a `Body/Default`
Antes de añadir el término `gloss * 0.625`, el shader muestrea `_StripeTexture` (canal `.r`) en UV0 (o UV1 si `_StripeUV1 == 1`) desplazado por `float2(0, _StripeSpeed * time)` y aplica el remap lineal:
```hlsl
float rawStripe = _StripeTexture.Sample(sampLinear, stripeUV).r;
float stripeMask = saturate(
    (rawStripe - _StripeRemap1.x) * (_StripeRemap1.w - _StripeRemap1.z)
    / max(_StripeRemap1.y - _StripeRemap1.x, 1e-5) + _StripeRemap1.z
);

// El término base (overlay*0.85 + fresnel + 0.15) se multiplica por stripeMask ANTES del gloss:
float basePreGloss = baseOverlay * 0.85 + fresnel + 0.15;
shade = saturate(stripeMask * basePreGloss + gloss * 0.625);
```
Esto hace que las rayas atigradas oscurezcan de forma natural hacia `_BottomColor` / `_MiddleColor` a lo largo de la misma rampa de 3 colores, mientras que el brillo gelatinoso (`gloss * 0.625`) sigue brillando limpiamente por encima de las rayas.

---

## 3. Shaders de Capa Facial (`slime_face_LOD0`)

La malla `face.smesh` (`slime_face_LOD0`, 73 vértices) se renderiza en la **misma posición y transformación local `(0,0,0)`** que `body.smesh` en dos pasadas *AlphaTest* (`QUEUE = AlphaTest+1`, sin proyectar sombras): **Ojos** y **Boca**.

### 3.1 Ojos (`SR/AMP/Slime/Face/Eyes Default` — `eyeHappy` pid=82)
Fuente verificada: `SR_AMP_Slime_Face_Eyes_Default_dxbc.asm` (`ps_4_0`, líneas 301–393).
- **Atlas**: `_FaceAtlas` = `textures/face_default_happy.png` (64×64, Linear/UNORM), muestreado en `uv * 0.5` tras aplicar:
  1. Pequeña perturbación orgánica con `_Drips` (`tarr_dpt`) de amplitud `0.01`.
  2. Animación sutil de escala (`_ScaleAmplitude = 0.05`, `_XScaleSpeed = 2.0`, `_YScaleSpeed = -1.0`) y *wiggle* (`_WiggleAmplitude = 0.01`, `_YWiggleSpeed = -2.0`).
- **Máscara SDF nítida**:
  - `maskSoft = smoothstep(_EyeSmoothStepBase - 0.10, _EyeSmoothStepBase + 0.10, atlas.r)`
  - `maskHard = smoothstep(_EyeSmoothStepBase - 0.025, _EyeSmoothStepBase + 0.025, atlas.r)` (con `_EyeSmoothStepBase = 0.5`)
  - Recorte: `clip(vertexColor.r * maskHard - _Cutoff)` (`_Cutoff = 0.5`; en `slime_face_LOD0` sin VC se toma `1.0`).
- **Coloración RGB por canales + paralaje tangente**:
  - Canal **B** (brillo/iris interior, con paralaje `_DepthBlue`): `blueMask = smoothstep(base - 0.025, base + 0.025, atlasBlue.b)` → `col = lerp(_EyeRed, _EyeBlue, blueMask)`
  - Canal **G** (anillo medio, con paralaje `_DepthGreen`): `col += (atlasGreen.g * maskSoft) * _EyeGreen`
  - **Destellos especulares procedurales en ambos ojos (`_EyeGlare = 0.2`)**: dos círculos suaves en espacio UV (`uv * 25.0 - viewTS.xy * 2.5`) centrados en `(5.70, 13.845)` y `(19.15, 13.845)` que se desplazan dinámicamente con el ángulo de la cámara y se suman como brillo blanco `* _EyeGlare * maskSoft`.
- **Paleta exacta (`eyeHappy` pid=82)**:
  - `_EyeRed` = `(0.1137, 0.0392, 0.0118)` (marrón oscuro contorno)
  - `_EyeGreen` = `(0.3137, 0.1216, 0.0275)` (marrón cálido medio)
  - `_EyeBlue` = `(0.9528, 0.8915, 0.8764)` (blanco crema interior)

### 3.2 Boca (`SR/AMP/Slime/Face/Mouth Default` — `mouthHappy` pid=93 y `mouthTabby` pid=98)
Fuente verificada: `SR_AMP_Slime_Face_Mouth_Default_dxbc.asm` (`ps_4_0`, líneas 437–578).
- **Atlas**:
  - Slime Rosa: `textures/face_default_happy.png` (`_MouthSmoothStepBase = 0.6`)
  - Slime Atigrado: `textures/face_tabby_happy.png` (`_MouthSmoothStepBase = 0.5`)
- **Canal utilizado**: `mouthSDF = 1.0 - atlas.a` (el canal **Alfa** del atlas almacena la boca invertida!).
- **Paralaje 3D interior**: desplaza el muestreo del interior de la boca en espacio tangente (`-0.0375` y `+0.0225` según `viewTS.xy`) para dar profundidad real a la cavidad bucal y la lengua procedural.
- **Gradiente de 3 tonos**:
  - `_MouthTop` = `(0.2471, 0.0000, 0.1373)` (fondo oscuro)
  - `_MouthMid` = `(0.4941, 0.0157, 0.0196)` (rojo medio)
  - `_MouthBot` = `(0.7529, 0.1451, 0.2588)` (rosa lengua / borde inferior)

---

## 4. Entorno del Rancho (`SR/Paintlight/Triplanar Topper` y `Topper Only`)

Los suelos, colinas y rocas del Rancho utilizan proyección **Triplanar en espacio de mundo** con capa superior (*Topper*) orientada a caras hacia arriba (`+Y`), máscaras de profundidad y modulación por **Vertex Colors** + iluminación hemisférica/solar:

- **Suelo / Césped (`grass_reef.smat.json` — `objGrassReef01`, `SR/Paintlight/Triplanar Topper Only`)**:
  - `_Topper_MainTex`: `envGrassReef01.png` (sRGB)
  - `_TopperDetailTex`: `envGrassReef02.png` (sRGB)
  - `_TopperDepth` / `_TopperSpecular`: `dptGrassQuar01.png` (Linear)
  - `_DetailNoiseMask`: `perlinnoise.png` (Linear)
  - `_RampUpper` = `(0.6324, 0.5379, 0.3348)`, `_SeaLevelRampLower` = `(0.3098, 0.4078, 0.3922)`
- **Rocas del Rancho (`rock_reef.smat.json` — `envReefRocky01`, `SR/Paintlight/Triplanar Topper`)**:
  - `_PrimaryTex`: `envRocky09.png` | `_DetailTex`: `envRocky02.png` | `_Depth`: `dptHexes.png`
  - `_Topper_MainTex`: `envRocky02.png` | `_TopperDetailTex`: `envSand01.png` | `_TopperDepth`: `dptStoneRough01.png`
- **Iluminación base de `level3` (`ranch_lighting.json`)**:
  - `ambient_sky` (sRGB): `(0.8392, 0.6980, 0.5216)` → lineal `(0.6724, 0.4452, 0.2346)`
  - `ambient_equator` (sRGB): `(0.8392, 0.6975, 0.5233)`
  - `ambient_ground` (sRGB): `(0.8392, 0.6975, 0.5233)`
  - `fog_color` (sRGB): `(0.4314, 0.8784, 0.6902)`

---

## 5. Verificación en Vivo con Captura RenderDoc (`ranch_slimes.rdc` — COMPLETADA)

Analizada la captura real del Rancho (`assets_cooked/phase1/captures/ranch_slimes.rdc`, 1920×1080, referencia visual en `ranch_slimes_thumb.png`) mediante [analyze_rdc_xml.py](file:///c:/Users/Ferale/Documents/SlimeRancherRemake/tools/analyze_rdc_xml.py):

### 5.1 Espacio de Color Real de Renderizado (Hallazgo Crítico)
- **Todos los RenderTargets principales y de post-procesado usan `DXGI_FORMAT_R8G8B8A8_UNORM` (espacio Gamma / SDR, NO HDR lineal).**
- Los valores `cb0` enviados a la GPU en vivo coinciden exactamente con los valores **sRGB/Gamma** extraídos de los materiales (ej. Pink `_TopColor = (1.0, 0.4275, 0.6510)`, `_MiddleColor = (1.0, 0.2353, 0.3137)`, `_BottomColor = (0.4196, 0.0, 0.2706)`).
- **Implicación para Vulkan (Fase 2)**: para replicar el color 1:1 exacto sobre nuestro swapchain `VK_FORMAT_B8G8R8A8_SRGB`, evaluaremos las ecuaciones del shader de Slime directamente en **espacio Gamma** y aplicaremos `sRGBToLinear(gammaRgb)` al final del Pixel Shader (o renderizaremos a un target `UNORM` antes del blit), evitando cualquier desviación en medios tonos o brillos.

### 5.2 Luz de Escena en Vivo (`cb2[0]`)
- Valor en vivo capturado en `cb2[0]` (`chunks 2472, 2493, 2496`): **`(0.4196, 0.3490, 0.2608, 0.0)`**.
- Al multiplicarse por `2.0` en el shader (`twoLight = 2.0 * cb2[0]`), equivale exactamente a **`(0.8392, 0.6980, 0.5216)`** = `m_AmbientSkyColor` de `level3` (`ranch_lighting.json`).
- Fórmula final verificada en vivo:
  `finalRgb = lerp(rampColor * float3(0.8392, 0.6980, 0.5216), rampColor + gloss * 0.625, 0.80)`.

### 5.3 Orden Exacto de Draw Calls y Pipeline States (Cuerpo, Accesorios, Boca y Ojos)
1. **Cuerpo Slime Rosa** (`chunk 2472`, `slime_default`, `IndexCount=1296`):
   - `Blend = OFF`, `DepthEnable = true`, `DepthWrite = ALL`, `DepthFunc = GREATER_EQUAL` (reversed-Z DX11 → **`LESS_EQUAL`** en Vulkan), `Cull = BACK`.
2. **Orejas y Cola Atigrado** (`chunk 2493`, `ears_n_tail_LOD0`, `IndexCount=804`) y **Cuerpo Atigrado** (`chunk 2496`, `slime_default`, `IndexCount=1296`):
   - Mismo pipeline state opaco (`Blend = OFF`, `DepthWrite = ALL`, `Cull = BACK`), shader `SR/AMP/Slime/Body/Stripe`.
3. **Boca** (`chunks 3301, 3314`, `IndexCount=1296`) y **Ojos** (`chunk 3326`, `IndexCount=1296`):
   - Se dibujan directamente sobre la malla `slime_default` (`IndexCount=1296`) usando `UV0` frontal (`[0, 1]`; la espalda queda fuera de `[0, 1]` y se recorta vía `saturate` + `discard_nz`) y `COLOR = (1, 1, 1, 1)`.
   - **Blend State exacto**: **Premultiplied Alpha** — `BlendEnable = true`, `SrcBlend = ONE`, `DestBlend = INV_SRC_ALPHA`, `BlendOp = ADD`, `SrcBlendAlpha = ONE`, `DestBlendAlpha = INV_SRC_ALPHA`.
   - **Depth State exacto**: `DepthEnable = true`, `DepthWrite = ALL`, `DepthFunc = LESS_EQUAL` (en Vulkan), `Cull = BACK`, `DepthBias = 0`.

### 5.4 Cadena de Post-Procesado Detectada
- Tras la escena principal en `1920×1080` (`R8G8B8A8_UNORM`), el juego ejecuta una pirámide ligera de Bloom (`960×540` → `480×270` blur → composición `1920×1080`) antes del HUD.
- Captura de referencia guardada en `assets_cooked/phase1/captures/ranch_slimes_thumb.png` (`1920×1080` PNG) lista para la skill `visual-check` en la Fase 2.
