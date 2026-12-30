<h1 align="center">
  <img src="docs/artwork/mariachii.webp" width="100%" alt="Mariachii">
</h1>

<p align="center">
  <a href="#empezar"><img src="docs/artwork/badges/platform.svg" alt="Plataforma — PS5 y PS5 Pro"></a>
  <a href="docs/gpu-architecture.md"><img src="docs/artwork/badges/graphics.svg" alt="Gráficos — Vulkan 1.3"></a>
  <a href="docs/kernel-and-threading.md"><img src="docs/artwork/badges/emulation.svg" alt="Emulación de alto nivel (HLE)"></a>
  <a href="LICENSE"><img src="docs/artwork/badges/license.svg" alt="Licencia — GNU GPL v3"></a>
</p>

<p align="center">
  <strong>Emulación open-source de Switch 2 para PlayStation 5 y PS5&nbsp;Pro</strong><br>
  Proyecto original creado por <a href="https://github.com/mihawk-99">mihawk-99</a> &nbsp;·&nbsp; <a href="https://x.com/Mihawk9_9">@Mihawk9_9 en X</a><br>
  <strong>MariachiiPS5N</strong> es un fork no oficial de <a href="https://github.com/mihawk-99/PS5_Mariachii">PS5_Mariachii</a> orientado a mejorar el rendimiento y la estabilidad en la <strong>PS5 estándar (Fat/Slim)</strong>.
</p>

<p align="center">
  <a href="docs/releases/alpha-1.3.md">Notas de Alpha 1.3</a> &nbsp;·&nbsp;
  <a href="README.fr.md" lang="fr">Français</a> &nbsp;·&nbsp;
  <a href="#arquitectura">Arquitectura</a> &nbsp;·&nbsp;
  <a href="#compatibilidad">Compatibilidad</a> &nbsp;·&nbsp;
  <a href="#empezar">Empezar</a> &nbsp;·&nbsp;
  <a href="#biblioteca-y-controles">Biblioteca y controles</a> &nbsp;·&nbsp;
  <a href="#colaborar">Colaborar</a> &nbsp;·&nbsp;
  <a href="#licencia-y-términos-de-terceros">Licencia</a>
</p>

<p align="center">
  <img src="docs/artwork/important-warning.svg" width="100%" alt="Aviso importante sobre piratería y software permitido">
</p>

## Mariachii es un proyecto homebrew independiente, no un proyecto de piratería.

- **No se fomenta la piratería.**
- **Usa solo software que estés autorizado a ejecutar y copiar.** Esto incluye actualizaciones, contenidos adicionales y copias locales necesarias durante el juego. Tener un archivo sin cifrar no demuestra por sí solo que tengas esos permisos.
- **No se incluyen juegos comerciales ni archivos de sistema del sistema invitado.** Mariachii usa emulación de alto nivel (HLE) para ofrecer los servicios que llama el software. No necesitas un volcado del firmware de la consola invitada, una BIOS ni claves de descifrado de juegos.
- **Sin descifrado de juegos.** Mariachii no importa claves de descifrado, no descifra paquetes de juegos cifrados ni ofrece herramientas para saltar protecciones de copia.
- **Mantén fuera de este proyecto las copias y enlaces no autorizados.** No pidas ni compartas juegos propietarios, firmware, claves ni instrucciones para eludir controles de acceso en este proyecto.

---

## Sobre este fork

**MariachiiPS5N** es un fork público y no oficial de [mihawk-99/PS5_Mariachii](https://github.com/mihawk-99/PS5_Mariachii), creado por [Pyromesis](https://github.com/Pyromesis). No está afiliado a mihawk-99 ni a Sony Interactive Entertainment.

El objetivo de este fork es que Mariachii rinda mejor en una **PS5 normal (modelo base Fat/Slim)**, donde el presupuesto de memoria Direct Memory (~10,8 GiB) y el ancho de banda GDDR6 (448 GB/s, 36 CU) son más ajustados que en PS5 Pro. Para ello parte de Alpha 1.3 e integra mejoras centradas en:

- **Menos stutter y arranques en frío más rápidos:** caché de pipelines más estable al crecer, reutilización de la caché del driver para pipelines internos, tablas planas de análisis de shaders, plegado de compute vacío, precarga opcional de compute y guarda opcional del contador durante compilaciones bloqueantes.
- **Más FPS y menos trabajo en CPU/GPU:** filtros de búsqueda de texturas y render targets con mejor mezcla hash, barreras compute por imagen, scratch LDS sin conflictos de banco en el decoder ASTC, streaming de `nn_prep`, rotación de buffers de staging durante el drenado y ajuste adaptativo de presentación.
- **Memoria y estabilidad:** no liberar memoria del invitado mientras un frame aún la lee, limpieza exacta de rangos, evitar carreras de liberación de texturas, índices directos a través de mapeos GPU fragmentados y drenado de presents antes de apagar la generación de frames.
- **Corrección visual:** decodificación sRGB de render targets UNORM sampleados con TIC sRGB, seguimiento de las dos palabras de handles de textura divididos y mejor ajuste de compresión BC1/BC3.
- **Compatibilidad:** máscara de núcleos de CPU permitidos según el NPDM y decodificador de vídeo con hilo propio para evitar saltos de fotogramas.

Las mejoras se basan en PRs abiertos del proyecto original y en ajustes de integración revisados para no alterar los invariantes de Alpha 1.3 en PS5 (límites de pase, `sync_mode=1`, consultas de exposición/oclusión y `WARPSYNC`/`BSYNC` en RDNA2). Consulta [docs/performance-audit.md](docs/performance-audit.md) para las mediciones históricas del proyecto original.

## Arquitectura

Mariachii traduce las instrucciones ARM64 del juego para el procesador de PS5. Su motor gráfico agrupa los comandos de dibujado en lotes que cuatro workers preparan en paralelo. El motor conserva el orden que espera el juego y puede empezar a leer los comandos del siguiente frame mientras los workers terminan el actual.

<a href="docs/artwork/architecture.svg">
  <img src="docs/artwork/architecture.svg" width="100%" alt="Arquitectura de Mariachii. El loader arranca el juego. La CPU y el kernel lo ejecutan usando la memoria invitada. El renderer decodifica los comandos gráficos, graba el trabajo en paralelo y envía el frame a la PS5 para mostrarlo.">
</a>

<p align="center">
  <a href="docs/artwork/architecture.svg">Diagrama a tamaño completo</a> &nbsp;·&nbsp;
  <a href="docs/architecture.md">Guía de arquitectura</a> &nbsp;·&nbsp;
  <a href="docs/gpu-architecture.md">Pipeline gráfico</a>
</p>

## Compatibilidad

**Mariachii es experimental.** La mayor parte de las pruebas del proyecto original se hicieron en PS5 Pro; este fork añade mejoras específicas para la PS5 estándar, pero sigue siendo un proyecto en desarrollo. Algunos programas funcionan bien, mientras que otros presentan errores de renderizado, se congelan al cambiar de zona o no llegan a arrancar. El rendimiento varía según el software, la escena y el modelo de consola.

Mantener 60 FPS sostenidos sigue siendo el objetivo. Las prioridades actuales incluyen cargar las texturas a tiempo, reducir el stutter durante los cambios de zona y evitar el agotamiento de memoria en sesiones largas, especialmente bajo el presupuesto de memoria de la PS5 base.

## Empezar

Necesitas una PS5 o PS5 Pro ya configurada para ejecutar homebrew. Comprueba los términos que se aplican a tu consola y tu software. Mariachii no configura el software del sistema ni proporciona autorización de plataforma.

**La primera vez que cada jugador abre Home**, pulsa **Cruz** para continuar con descargas automáticas o **Círculo** para usar Home sin conexión para todos. Usa **L1/R1** para leer el aviso en otro idioma antes de cualquier petición. [¿Qué se descarga?](DOWNLOADS.md)

1. **Instala Mariachii.** Extrae `PPSA99021.zip` y copia toda la carpeta `PPSA99021` a `/data/homebrew/` en tu consola. Para compilar la misma versión tú mismo, usa el `Mariachii-Source.tar.gz` adjunto y la [guía de compilación desde fuentes](docs/releasing.md).
2. **Añade tu software.** Coloca aplicaciones homebrew `.nro` o paquetes `.nup` sin cifrar compatibles en `/data/mariachii/roms/` en la consola o en `mariachii/roms/` en la raíz de una unidad USB. Los paquetes pueden combinar archivos base, actualizaciones y contenido adicional automáticamente. Mariachii no puede verificar compras ni conceder derechos de acceso.
3. **Inicia un título.** Abre Mariachii desde tu lanzador de homebrew. Si la biblioteca está vacía, elige **Actualizar biblioteca**. Selecciona un título con **Cruz**. El atajo predeterminado para volver a la biblioteca es **Touchpad + L1**.

**Las partidas guardadas** se quedan en la consola, incluso cuando el software se ejecuta desde USB. Las partidas del primer jugador están en `/data/mariachii/save/`. Los demás jugadores usan `/data/mariachii/profiles/<número>/save/`. Haz una copia de seguridad de las partidas de cada jugador antes de probar una compilación nueva.

## Biblioteca y controles

- **Mariachii GameDB.** La biblioteca lee la información interna de cada juego y usa su ID de aplicación para buscar títulos que faltan. Elige entre 32 idiomas de interfaz en **Ajustes → Idioma de la interfaz**. Los menús siguen tu elección, incluida la navegación de derecha a izquierda en árabe. Los títulos de la biblioteca lo usan cuando está disponible.
- **Idioma del juego.** Cada jugador puede elegir entre 18 opciones en **Ajustes → Sistema/Idioma del juego**. La preferencia surte efecto la próxima vez que se inicie un juego compatible. Los juegos con sus propios ajustes de idioma pueden sobrescribirla.
- **DualSense.** Inspecciona el mando en 3D, prueba sticks y gatillos, y reasigna botones en **Ajustes → Mandos**. La reasignación cambia los controles de juego mientras la navegación de menús sigue igual.
- **Pantalla.** Ajusta VSync en **Gráficos y pantalla**. La **Superposición de rendimiento** muestra la tasa de fotogramas y la compilación de shaders en vivo en modo Completo. Puedes simplificarla o desactivarla en Ajustes.

### Descargas y juego sin conexión

Puedes navegar y jugar sin conexión. **Ajustes → Gráficos y pantalla → Modo sin conexión** pausa las descargas de nombres, carátulas y eventos para todos los jugadores. El catálogo integrado y el contenido guardado anteriormente siguen disponibles. También puedes crear un archivo vacío `/data/mariachii/offline.mode` antes de arrancar.

- **Descargar nombres y carátulas** está activado por defecto. Mariachii busca nombres que faltan en Switchbrew y descarga metadatos, logotipos y fondos desde LaunchBox. Puedes desactivarlo para cada jugador en **Ajustes → Gráficos y pantalla**.
- **Descargar eventos** está activado por defecto. Home consulta GitHub Pages para buscar actualizaciones. Puedes desactivarlo por separado en el mismo menú.

Estos servicios pueden ver tu dirección IP y los archivos solicitados. Las peticiones de imágenes pueden identificar juegos que aún no has jugado. Home empareja catálogos localmente y no sube tus partidas guardadas, tu biblioteca ni tus rutas. **Borrar caché de carátulas** en el mismo menú elimina los nombres y carátulas descargados para todos los jugadores. Para evitar que la caché se vuelva a llenar, activa antes el Modo sin conexión. Consulta la [guía en inglés y francés](DOWNLOADS.md).

## Colaborar

El proyecto original Mariachii acepta contribuciones solo mediante [pull requests](https://github.com/mihawk-99/PS5_Mariachii/pulls). Los issues de GitHub están desactivados.

Describe qué cambió y cómo lo probaste. Para mejoras de rendimiento, incluye el modelo de consola y mediciones antes/después. Mantén los archivos de juego y las partidas privadas fuera de los pull requests. La [guía de desarrollo](docs/README.md) cubre la arquitectura, la suite de pruebas y las mediciones de rendimiento.

Para código o ilustraciones de otro proyecto, enlaza la versión original, explica qué cambiaste e incluye su licencia y créditos. Comparte solo material que tengas permiso para contribuir y redistribuir.

## Licencia y términos de terceros

Mariachii es software libre bajo la [Licencia Pública General de GNU, versión 3](LICENSE), distribuido sin garantía en la medida permitida por la ley. Puedes modificarlo y redistribuirlo bajo esos términos. Los archivos individuales, el software de terceros y los recursos conservan sus [propios avisos y licencias](NOTICE.md).

**Mariachii usa código de [FFmpeg](https://ffmpeg.org/) bajo la [GNU LGPL versión 2.1 o posterior](LICENSES/LGPL-2.1.txt).** El `Mariachii-Source.tar.gz` correspondiente acompaña a cada ZIP público de PS5. Incluye el código fuente y las [instrucciones para recompilar y volver a enlazar](docs/releasing.md), también con bibliotecas multimedia modificadas.

Consulta los [orígenes de componentes](docs/component-origins.md), los [créditos de mandos](ui/assets/Controllers.txt), los [proveedores de fuentes y datos](ui/assets/LICENSE-GameDB.txt) y el [catálogo sin conexión](ui/assets/GameDB.txt). Descargar contenido no te concede derechos adicionales para publicarlo. Para atribución o dudas sobre derechos, [contacta con Mihawk](https://x.com/Mihawk9_9) indicando el nombre del archivo, la versión y los detalles relevantes.

Todas las marcas comerciales pertenecen a sus respectivos propietarios. Mariachii es independiente de Sony Interactive Entertainment y Nintendo. Ninguna de las dos empresas patrocina ni respalda el proyecto.

Este producto incluye software desarrollado por la Universidad de California, Berkeley y sus colaboradores. Este producto incluye software desarrollado por la Fundación NetBSD, Inc. y sus colaboradores. Este producto incluye software desarrollado por Chris Provenzano. Este producto incluye software desarrollado por HD Associates, Inc. y Jukka Antero Ukkonen.

<p align="center"><img src="docs/artwork/tram-line.svg" width="100%" alt=""></p>

<p align="center">
  <a href="ui/README.md#using-the-launcher">Controles</a> &nbsp;·&nbsp;
  <a href="https://github.com/mihawk-99">GitHub del proyecto original</a> &nbsp;·&nbsp;
  <a href="https://github.com/Pyromesis/MariachiiPS5N">MariachiiPS5N</a> &nbsp;·&nbsp;
  <a href="LICENSE">GNU GPL v3</a>
</p>
