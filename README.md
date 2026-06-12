* 程琦
* 23307130173

最佳模型权重见：https://www.modelscope.cn/datasets/avalanches/CS30064_PJ2_best_models/files

---
## CIFAR-10 网络训练
源代码见 `codes/CIFAR_10_Network`，使用 hydra 进行实验配置

`codes/CIFAR_10_Network/conf/experiment` 为 CIFAR-10 训练中使用的完整配置单

完整实验复现：
```bash
python codes/CIFAR_10_Network/run_experiments.py
```

或者多 GPU 异步实验
```bash
python codes/CIFAR_10_Network/run_experiments_async.py
```

指定实验复现
```bash
python codes/CIFAR_10_Network/train.py experiment=wrn-28-10-prelu
```

## VGG-BatchNorm 实验
源代码见 `codes/VGG_BatchNorm`

完整复现：
```bash
python codes/VGG_BatchNorm/VGG_Accuracy.py  # 准确率实验
python codes/VGG_BatchNorm/VGG_Loss_Landscape.py  # Loss Landscape 实验
```
