import insightface
from insightface.app import FaceAnalysis

print("InsightFace version:", insightface.__version__)

app = FaceAnalysis(providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))
print("Model siap dipakai!")