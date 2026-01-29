# Refining False Detections: An Efficient Network Focused on Error-Prone Regions in Infrared Small Target Detection

This is the official open-source repository for the paper **"Refining False Detections: An Efficient Network Focused on Error-Prone Regions in Infrared Small Target Detection"**.

The overall network architecture is shown below:

![Network Architecture](Fig/network.png)

## Dataset Format

The dataset should be organized in the following structure:

```
├── ./datasets/
│    ├── NUDT-SIRST
│    │    ├── images
│    │    │    ├── 000001.png
│    │    │    ├── 000002.png
│    │    │    ├── ...
│    │    ├── masks
│    │    │    ├── 000001.png
│    │    │    ├── 000002.png
│    │    │    ├── ...
│    │    ├── img_idx
│    │    │    ├── train_NUDT-SIRST.txt
│    │    │    ├── test_NUDT-SIRST.txt
│    ├── ...
```

### Dataset Structure Explanation

- **images/**: Contains the input infrared images
- **masks/**: Contains the corresponding ground truth mask images (binary segmentation masks)
- **img_idx/**: Contains text files listing the image names for training and testing sets
  - `train_<dataset_name>.txt`: List of training image names (without extension)
  - `test_<dataset_name>.txt`: List of test image names (without extension)

## Training

The training process consists of two stages:

### Stage 1: Train the First-Stage Network (SegNet)

First, train the first-stage network with `--freeze=False`:

```bash
python train.py \
    --dataset_path ./datasets/ \
    --dataset_name ${DATASET_NAME} \
    --epochs ${EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --base_lr ${BASE_LR} \
    --min_lr ${MIN_LR} \
    --img_size ${IMG_SIZE} \
    --device ${DEVICE} \
    --freeze False \
    --weight None
```

This will train the SegNet model and save the best model weights in the `./weights/` directory.

### Stage 2: Train the Second-Stage Network (Graph Model)

After training the first stage, load the trained weights and freeze the first-stage network (`--freeze=True`) to train the second-stage network:

```bash
python train.py \
    --dataset_path ./datasets/ \
    --dataset_name ${DATASET_NAME} \
    --epochs ${EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --base_lr ${BASE_LR} \
    --min_lr ${MIN_LR} \
    --img_size ${IMG_SIZE} \
    --device ${DEVICE} \
    --freeze True \
    --weight weights/<stage1_best_model>.pth
```

**Note**: Replace `<stage1_best_model>.pth` with the actual filename of your trained first-stage model.

## Testing/Inference

### Standard Inference

For standard inference, set `--freeze=True`:

```bash
python test.py \
    --dataset_path ./datasets/ \
    --dataset_name ${DATASET_NAME} \
    --weight weights/<best_model>.pth \
    --device ${DEVICE} \
    --freeze True
```

### Speed Testing (Deployment Mode)

To test the final inference speed, set `--deploy=True`:

```bash
python test.py \
    --dataset_path ./datasets/ \
    --dataset_name ${DATASET_NAME} \
    --weight weights/<best_model>.pth \
    --device ${DEVICE} \
    --freeze True \
    --deploy True
```

This will convert the model to deployment mode and report the average inference time and FPS.

## Citation

If you find the code useful, please consider citing our paper using the following BibTeX entry.
```
@ARTICLE{11347587,
  author={Du, Weilin and Hu, Yi and Zhang, Sen and Yuan, Xiupeng and Liu, Yuan},
  journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing}, 
  title={Refining False Detections: An Efficient Network Focused on Error-Prone Regions in Infrared Small Target Detection}, 
  year={2026},
  volume={19},
  number={},
  pages={4358-4372},
  keywords={Feature extraction;Computational efficiency;Accuracy;Object detection;Visualization;Transformers;Convolution;Location awareness;Interpolation;Image edge detection;Coarse-to-fine segmentation;deep learning;feature alignment;graph convolution;infrared small target detection (IRSTD)},
  doi={10.1109/JSTARS.2026.3653473}}
```

## Acknowledgments

We would like to thank the following repositories for their valuable contributions:

- The dataset loading and evaluation metrics are borrowed from [SCTransNet](https://github.com/xdFai/SCTransNet) and [BasicIRSTD](https://github.com/XinyiYing/BasicIRSTD).
- The graph convolutional network components are borrowed from [Efficient-AI-Backbones](https://github.com/huawei-noah/Efficient-AI-Backbones).

## Contact

For any questions regarding this work, please feel free to raise issues or contact us via email: [duweilin@mail.sitp.ac.cn](mailto:duweilin@mail.sitp.ac.cn)



