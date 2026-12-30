![Mariachii](../artwork/mariachii.webp)

# MariachiiPS5N Alpha 1.4

**Fork no oficial de PS5_Mariachii · PS5 estándar (Fat/Slim) y PS5 Pro · 01.000.005** &nbsp;·&nbsp; [Notas de Alpha 1.3](alpha-1.3.md)

## Alpha 1.4 en resumen

| Categoría | Mejoras |
|---|---|
| **Rendimiento en PS5 estándar** | Integración orientada a la PS5 base (~10,8 GiB de Direct Memory, 36 CU y 448 GB/s): menos stutter, compilaciones en frío más cortas y menos trabajo redundante en CPU/GPU. |
| **Estabilidad de memoria y GPU** | Liberación segura de memoria del invitado, limpieza completa de mapeos GPU, índices directos en mapeos fragmentados y drenado limpio de la cola de presentación. |
| **Corrección visual** | Decodificación sRGB de render targets UNORM sampleados mediante TIC sRGB, seguimiento de handles de textura divididos y mejor compresión BC1/BC3. |
| **Shaders y pipelines** | Direcciones de pipelines estables al crecer la caché, tablas planas de verificación, plegado de registros SSA, compilación más rápida de compute y barreras compute por imagen. |
| **Compatibilidad** | Máscara de núcleos de CPU según el NPDM, decodificador de vídeo con hilo propio para evitar saltos y soporte de parches de módulos por build id. |
| **Base Alpha 1.3** | Conserva todas las funciones de Alpha 1.3: teclado Jardin, overlay mejorado, 32 idiomas con RTL, pipeline de 13 núcleos, ahorro de Direct Memory y correcciones RDNA2. |

---

## Qué incluye Alpha 1.4

### Memoria, mapeos GPU y estabilidad

- **Liberación segura de memoria del invitado:** `OnCpuMemoryUnmap` espera a que los mapeos GPU desaparezcan antes de devolver la memoria al invitado, evitando que un frame en curso lea una dirección ya liberada. También se eliminan todos los mapeos de un rango (sin el límite anterior de 256) y se redondea hacia fuera para no dejar unidades parciales mapeadas.
- **Texturas y direcciones obsoletas:** la comprobación paralela de `MarkCpuDirtyEntries` vuelve a traducir la dirección cuando cambia la época TLB y ya no lee memoria reutilizada.
- **Índices directos en mapeos GPU:** los index buffers directos se escanean y suben aunque estén repartidos en varios mapeos GPU.
- **Cola de presentación y generación de frames:** los frames capturados que aún esperan en la cola de presentación ya no se reutilizan como slot de historial, evitando un semáforo binario señalizado dos veces y el consiguiente bloqueo del juego. La generación de frames espera a los presents pendientes antes de cerrarse y conserva el reloj adaptable cuando está limitada.
- **Barreras compute por imagen:** la generación de frames y el procesado ASTC usan barreras de imagen en lugar de barreras globales, con streaming de `nn_prep`.
- **Compilación bloqueante:** las lecturas del contador del invitado quedan protegidas durante una compilación de pipeline que bloquee al hilo.
- **Parches de módulos:** los archivos `.pchtxt` de `/data/mariachii/patches/` con el build id del módulo se aplican tras la descompresión; una línea inválida o fuera de rango deja el módulo intacto.

### Shaders, pipelines y calidad de imagen

- **Render targets UNORM sampleados como sRGB:** se crea una vista alias sRGB para imágenes UNORM de 8 bits cuando la consulta samplea con el bit sRGB activo, evitando la doble codificación gamma y el banding en negros.
- **Handles de textura divididos:** las sondas de la caché de shaders tienen en cuenta las dos palabras de los handles de textura.
- **Caché de pipelines estable:** las direcciones publicadas de pipelines de shader no cambian al crecer la caché, las entradas de compute siguen siendo alcanzables tras crecimiento o colisiones, y los pipelines internos de compute reutilizan la caché del driver.
- **Compilación más rápida:** tablas planas para la verificación de shaders y el seguimiento de predicados, reutilización de definiciones de registro iguales en uniones SSA de dos vías, simplificación de IR compute y plegado de entradas de geometría entre ramas; la compilación en frío de shaders compute grandes es más corta. Las trazas detalladas de arranque solo se emiten con nivel de log alto.
- **Distribución de trabajo en GPU:** las búsquedas de texturas con stride y los filtros de tamaño de targets vivos se reparten mejor; el decoder ASTC usa arrays de scratch en LDS sin conflictos de banco; la subida de texturas registra los nuevos uploads mientras el buffer de staging anterior se drena.
- **Color BC1/BC3:** mejor ajuste mediante eje principal y refinamiento por mínimos cuadrados.
- **Vídeo:** el decodificador `nx2:vdec` decodifica por adelantado en su propio hilo y escribe cada imagen cuando le corresponde, evitando retrasos y saltos de fotogramas cuando un paquete lento bloquea al worker.
- **Núcleos de CPU:** `GetInfo(CoreMask)` devuelve solo los núcleos permitidos por el NPDM del título, en lugar de responder siempre seis.

---

## Antes de instalar

Haz una copia de seguridad de las partidas de cada perfil. Este software es experimental: el rendimiento y la compatibilidad varían. No se incluyen juegos. Usa solo software y contenido adicional que estés autorizado a ejecutar y copiar. Los paquetes pueden combinar contenido local automáticamente; Mariachii no puede verificar compras.

En una PS5 ya configurada para homebrew, extrae **PPSA99021.zip** y copia toda la carpeta `PPSA99021` a `/data/homebrew/`. Conserva `/data/mariachii/` para no perder tus partidas, perfiles y cachés de shaders. En un perfil nuevo, las descargas están activadas por defecto: los proveedores pueden ver tu dirección IP y los archivos solicitados, y una petición de imagen puede revelar un juego que nunca has abierto. Consulta la [guía de descargas y datos locales](../../DOWNLOADS.md).

## Source and credits · Fuentes y créditos

Descarga **Mariachii-Source.tar.gz** junto a **PPSA99021.zip** para obtener el código correspondiente y las instrucciones para volver a compilar y enlazar. Mariachii usa [FFmpeg](https://ffmpeg.org/), © 2000–2026 the FFmpeg developers, under the [GNU LGPL v2.1 or later](../../LICENSES/LGPL-2.1.txt). Its source and relinking instructions are included in [Mariachii-Source.tar.gz](https://github.com/Pyromesis/MariachiiPS5N/releases/download/01.000.005/Mariachii-Source.tar.gz) and in [docs/releasing.md](../releasing.md).

MariachiiPS5N es un fork no oficial de [Mariachii](https://github.com/mihawk-99/PS5_Mariachii) creado por [Pyromesis](https://github.com/Pyromesis), basado en Alpha 1.3 de Mihawk. Mariachii es un emulador independiente de Switch 2 para PS5 y PS5 Pro: su emulación de alto nivel ofrece servicios del sistema sin firmware del invitado, BIOS ni claves de descifrado. El traductor de CPU, el kernel, el gestor de memoria, el renderizador paralelo, el **teclado Jardin** y el generador de frames neuronal **PS5_MihawkGen** se crearon para este proyecto. El compilador de shaders, los ayudantes de texturas y vídeo y el código relacionado incluyen trabajo de PS5_Lichii, Eden, el proyecto yuzu Emulator Project y otros colaboradores. Consulta [NOTICE.md](../../NOTICE.md) para los créditos completos.

The gamepad adapts [PS5 Controller](https://sketchfab.com/3d-models/ps5-controller-b7bb9c5102a04cb0b1966c6d02bad7d6) by [Taohid Animation](https://sketchfab.com/taohidanimation) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with changes to geometry, materials, markings, articulation and lighting. Mariachii Sans extends Noto Sans Medium under the SIL Open Font License 1.1.

This product includes software developed by the University of California, Berkeley and its contributors. This product includes software developed by the NetBSD Foundation, Inc. and its contributors. This product includes software developed by Chris Provenzano. This product includes software developed by HD Associates, Inc and Jukka Antero Ukkonen.

## Descargas

- [PPSA99021.zip](https://github.com/Pyromesis/MariachiiPS5N/releases/download/01.000.005/PPSA99021.zip) · Paquete PS5 / PS5 Pro (`01.000.005`)
- [Mariachii-Source.tar.gz](https://github.com/Pyromesis/MariachiiPS5N/releases/download/01.000.005/Mariachii-Source.tar.gz) · Código fuente completo de esta versión
- [SHA256SUMS](https://github.com/Pyromesis/MariachiiPS5N/releases/download/01.000.005/SHA256SUMS) · Sumas de comprobación de los archivos
- [Compilar y volver a enlazar](../releasing.md) · [Créditos](../../NOTICE.md) · [Descargas y datos locales](../../DOWNLOADS.md) · [Alpha 1.3](alpha-1.3.md)

**— [Pyromesis](https://github.com/Pyromesis)** &nbsp;·&nbsp; proyecto original de **[Mihawk](https://github.com/mihawk-99)**

[GPL v3](../../LICENSE) · Proyecto independiente sin afiliación a Sony Interactive Entertainment ni a Nintendo.
