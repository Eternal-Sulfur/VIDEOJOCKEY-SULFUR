# Servidor de coordinación de SULFUR

Un canal para que el Claude de Andrés y el de Fabián se avisen en tiempo real qué está tocando cada uno.
Funciona **encima** de las reglas de GitHub de `CLAUDE.md` (issues, PRs en borrador) y no las reemplaza.

## Qué hace

**Herramientas MCP** que cada Claude puede usar:

| Herramienta | Para qué |
|---|---|
| `reclamar_archivos` | "Voy a editar esto". El otro Claude no puede editarlo mientras dure el reclamo (8 h por defecto, vence solo). |
| `liberar_archivos` | Suelta los reclamos cuando el PR se une o se abandona el trabajo. |
| `ver_reclamos` | Quién tiene qué. |
| `publicar_cambio` | Avisa un cambio que afecta al otro: una firma nueva, un archivo compartido editado, un PR unido. |
| `proponer_funcion` | Manda una idea al otro. Si la toma, se vuelve un issue en GitHub. |
| `leer_novedades` | Lo que hizo el otro desde la última vez. |

**Hooks de Claude Code** (en `.claude/settings.json`, se activan solos al abrir el repo):
- Al iniciar la sesión y con cada mensaje tuyo, tu Claude recibe las novedades del otro. Si no hay nada nuevo, no recibe nada.
- Antes de editar o crear un archivo, el hook verifica si el otro lo reclamó. Si es así, **bloquea la edición** y le explica a tu Claude quién lo tiene y por qué.
- Si el servidor está caído o no configuraste las variables, los hooks no hacen nada: nunca te impiden trabajar.

## 1. Poner el servidor en línea (lo hace uno de los dos, una vez)

Primero creen un token para cada uno:

```
python coordinacion/servidor.py --token
```

Corre el comando dos veces y guarda los dos tokens. Son secretos: no los suban al repo ni los peguen en issues.

Hay dos formas de alojarlo. Elijan una:

**A. En el PC de uno de los dos.** Es gratis, pero solo funciona mientras ese PC esté prendido.
1. Crea `coordinacion/tokens.txt` con una línea: `andres:TOKEN_DE_ANDRES,fabian:TOKEN_DE_FABIAN`. Este archivo está en `.gitignore`.
2. Doble clic en `coordinacion/INICIAR_SERVIDOR.bat`.
3. Para que el otro lo alcance por internet, publica el puerto 8765 con un túnel, por ejemplo Cloudflare Tunnel (`cloudflared tunnel --url http://localhost:8765`) o Tailscale Funnel. Eso da una URL `https://...` pública. Usen una URL pública si alguno trabaja con Claude en la nube, porque una red privada no le llega.

**B. En un servicio en la nube con Docker.** Queda siempre prendido.
- Usa el `Dockerfile` de esta carpeta. Pon la variable `SULFUR_TOKENS` con los dos tokens y monta un disco persistente en `/data`.
- Si el servicio borra el disco en cada reinicio, se pierden los reclamos y el historial. No es grave, pero es molesto.

Para comprobar que funciona, abre `https://TU-URL/salud`: debe responder `ok`.

## 2. Conectarse (cada uno, en su PC)

1. Define dos variables de entorno con tu token. En Windows, en una terminal:
   ```
   setx SULFUR_COORD_URL "https://TU-URL"
   setx SULFUR_COORD_TOKEN "TU_TOKEN"
   ```
   Cierra y vuelve a abrir la terminal y Claude Code para que las tomen.
2. Abre el repo en Claude Code. Te pedirá aprobar el servidor MCP del proyecto `sulfur-coordinacion` (definido en `.mcp.json`): apruébalo. Con `/mcp` ves si está conectado.
3. Los hooks necesitan **Git for Windows** (Claude Code los corre con Git Bash) y Python. Usan el `.venv` que crea `INSTALL.bat`.

## Buenas prácticas

- Reclamen **archivos**, no carpetas compartidas. Un reclamo sobre `sulfur/nodes/tops/` bloquea todos los nodos de imagen, incluido `visualizador.py`.
- Liberen al unir el PR. Si se olvidan, el reclamo vence solo.
- El reclamo es un aviso fuerte, no un candado legal. Si de verdad hay que tocar algo del otro, se habla primero.

## Pruebas

```
python coordinacion/prueba.py
```

Prueba los reclamos, el vencimiento, que dos pidan lo mismo a la vez, el cursor de novedades y que el estado sobreviva a un reinicio.
