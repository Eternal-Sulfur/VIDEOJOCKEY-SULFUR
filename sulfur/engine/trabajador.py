"""SULFUR - neural inference worker process (run by engine/neuronal.py; shared file: announce changes).

Runs ONNX sessions in its OWN process, so a graphics driver crash inside DirectML (seen on an NVIDIA laptop:
an access violation in nvwgf2umx.dll) kills only this worker, never SULFUR: neuronal.py then restarts it on the
CPU and remembers it. Started by path (no package import), talks over stdin/stdout with length-prefixed pickles:
  ("run", model_path, input_array) -> ("ok", output_array) | ("err", text)
  ("info",)                        -> ("ok", provider_in_use)
Argument: "gpu" (DirectML first, CPU fallback) or "cpu".
"""
import os
import pickle
import struct
import sys


def leer(f):
    cab = f.read(8)
    if len(cab) < 8:
        return None
    n = struct.unpack("<Q", cab)[0]
    datos = b""
    while len(datos) < n:
        b = f.read(n - len(datos))
        if not b:
            return None
        datos += b
    return pickle.loads(datos)


def escribir(f, obj):
    datos = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    f.write(struct.pack("<Q", len(datos)) + datos)
    f.flush()


def main():
    import onnxruntime as ort
    usar_gpu = len(sys.argv) > 1 and sys.argv[1] == "gpu" and "DmlExecutionProvider" in ort.get_available_providers()
    sesiones = {}
    entrada, salida = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr                      # nothing else may write to the protocol pipe

    def sesion(ruta):
        s = sesiones.get(ruta)
        if s is None:
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, (os.cpu_count() or 2) - 1)
            if usar_gpu:
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                s = ort.InferenceSession(ruta, so, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
            else:
                s = ort.InferenceSession(ruta, so, providers=["CPUExecutionProvider"])
            sesiones[ruta] = s
        return s

    while True:
        msg = leer(entrada)
        if msg is None:
            return
        try:
            if msg[0] == "run":
                if os.environ.get("SULFUR_PRUEBA_CAIDA") and sys.argv[1:2] == ["gpu"]:
                    os._exit(3)                  # tests: behave like a driver crash on the GPU
                s = sesion(msg[1])
                y = s.run(None, {s.get_inputs()[0].name: msg[2]})[0]
                escribir(salida, ("ok", y))
            elif msg[0] == "info":
                escribir(salida, ("ok", "gpu" if usar_gpu else "cpu"))
            else:
                escribir(salida, ("err", "unknown message"))
        except Exception as e:
            escribir(salida, ("err", f"{type(e).__name__}: {e}"))


if __name__ == "__main__":
    main()
