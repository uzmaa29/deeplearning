# deep learning notebooks

My practice repo for deep learning. I built most of these while learning, so they are experiments and not polished projects. Some runs are small on purpose (few epochs, subsets of data) so they finish on a free Colab GPU. Every number below comes from the notebook outputs saved in this repo.

## notebooks

| notebook | what it is | dataset | what it shows |
|---|---|---|---|
| `Neural_Network_Introduction` | McCulloch-Pitts neuron for AND / OR / NOT, and a perceptron for AND | logic gates | the very basics of how a neuron works |
| `customNN` | fully connected network written from scratch in NumPy, forward + backprop, with my own optimizers | MNIST | ~96.8% test accuracy with a small training subset |
| `MnistDigit` | from-scratch network, single layer vs multi layer, plus hyperparameter runs | MNIST | single layer 91.7%, multi layer 96.6% test accuracy |
| `DNN` | deep network + hyperparameter / optimizer comparison | MNIST | optimizer runs reached ~96.1% and ~96.3% test accuracy |
| `MLP_FASHION` | started an MLP on Fashion-MNIST | Fashion-MNIST | only data loading and sample images so far, model not built yet |
| `regularizatn` | baseline vs L1, L2, dropout, batch norm, early stopping (Keras) | MNIST | baseline 98.2%, dropout 98.3%, batch norm 98.1%, L2 97.5%, L1 97.1%, early stopping 97.0% test accuracy |
| `DATAAUG` | CNN with and without data augmentation | CIFAR-10 | baseline 69.1% vs augmented 68.6%. Augmentation did not help here, settings probably need tuning |
| `custom_cnn_vs_vgg16_cifar10` | custom CNN vs VGG16 transfer learning (frozen features) | CIFAR-10 (subset, 2000 test images) | CNN 49.6% vs VGG16 64.6% test accuracy, with only 5 and 3 epochs |
| `RNNvsLSTM` | SimpleRNN vs LSTM, last 12 months to predict the next month | airline passengers | LSTM slightly better: RMSE 56.2 vs 60.0, MAE 47.5 vs 50.9 |
| `AE_vs_VAE` | autoencoder vs variational autoencoder, 16-dim latent space for the AE | MNIST | reconstruction MSE: AE 0.0153, VAE 0.0417 (VAE trades reconstruction for a smooth latent space) |
| `dcgan_exp` | MNIST experiments: DCGAN, a teacher CNN, pruning, and knowledge distillation | MNIST (subsets) | teacher ~96.3% accuracy, pruned model 96.8%; DCGAN trained 5 epochs |
| `yolov11_unet_demo` | YOLOv11 object detection + a U-Net for segmentation | coco8 (YOLO), Oxford-IIIT Pet (U-Net) | YOLO mAP@0.50 0.68 on coco8's tiny val set; U-Net IoU 0.65 after 5 epochs |


## tech stack

Python, TensorFlow / Keras, NumPy, pandas, matplotlib, scikit-learn, Ultralytics (YOLO), TensorFlow Datasets, TensorFlow Model Optimization (pruning).

## how to run

Easiest: open a notebook in Google Colab, switch the runtime to GPU for the CNN, DCGAN, and YOLO notebooks, then Runtime > Run all. Datasets download by themselves.

Locally:

```
git clone https://github.com/uzmaa29/deeplearning.git
cd deeplearning
pip install tensorflow numpy pandas matplotlib scikit-learn tensorflow-datasets ultralytics
jupyter notebook
```

## what I learned

- Writing a network from scratch in NumPy made backprop finally click, much more than using Keras did.
- Regularization barely moved MNIST because the baseline was already strong. It matters more on harder data.
- Transfer learning beat my own CNN on CIFAR-10 even with very few epochs.
- My augmentation experiment made things slightly worse, which was a good reminder that it is not a free win.
- The VAE reconstructs worse than the plain autoencoder, but its latent space is the useful part.
- Small test sets (coco8, 29 time-series points) mean the numbers are only a rough signal.

## next

- Finish the Fashion-MNIST MLP.
- Retrain the CIFAR-10 comparison on the full data with more epochs.
- Save generated DCGAN images and YOLO detection outputs into the repo.
- Tune the augmentation settings.
- Add a `requirements.txt`.
