import onnx

model = onnx.load("yolov8n_opset20.onnx")
print(model.opset_import)

