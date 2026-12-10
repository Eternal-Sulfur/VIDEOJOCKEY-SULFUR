"""SULFUR launcher:  python -m sulfur [project.sulfur]"""
import sys, os, logging, traceback


def main():
    from .app import appdata
    logf = os.path.join(appdata(), "sulfur.log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(logf, encoding="utf-8"), logging.StreamHandler(sys.stdout)])
    log = logging.getLogger("sulfur")
    log.info("SULFUR starting (log at %s)", logf)
    try:
        from .app import App
        App(sys.argv[1] if len(sys.argv) > 1 else None).run()
    except Exception:
        log.error("Fatal error:\n%s", traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
