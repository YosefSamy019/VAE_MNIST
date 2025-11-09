# MNIST Variational Autoencoder (VAE) Project

This project demonstrates building, training, and analyzing a **Variational Autoencoder (VAE)** on the MNIST dataset using TensorFlow/Keras. The workflow includes dataset preparation, model creation, training, evaluation, visualization of reconstructions, generated images, and latent space.

---

## Project Structure

* **`utils/`**: Utility scripts (if any).
* **`train/`**: Folder to save model weights, architectures, and history files.
* **`MNIST dataset`**: Downloaded via `kagglehub`.

---

## Steps Overview

### 1. Environment Setup

* Imported necessary libraries: `numpy`, `pandas`, `matplotlib`, `seaborn`, `tensorflow`, `sklearn`, and `kagglehub`.
* Set random seeds for reproducibility.
* Defined key parameters such as:

  * Image shape (`28x28x1`)
  * Batch size and epochs
  * Latent dimension for the VAE

---

### 2. Dataset Download and Preparation

* Downloaded MNIST CSV dataset using `kagglehub`.
* Loaded and concatenated training and testing data.
* Converted features (`X`) to normalized floats in the range `[0,1]` and reshaped into `(28,28,1)`.
* Split the dataset into **train, validation, and test sets** using `train_test_split` with stratification to preserve class distribution.

**Visualization:**

* Displayed random images from the dataset with their labels.
  ![](imgs/img.png)
* Plotted a countplot to visualize the class distribution.
  ![](imgs/img_1.png)

---

### 3. Callbacks and Custom Utilities

* Implemented a **`HistoryCheckpoint`** callback to save training history to JSON.
* Defined a **`CustomModel`** wrapper to:

  * Load and save model weights
  * Train models with early stopping, learning rate reduction, and checkpoints
  * Store training history
* Ensured reproducibility and ease of saving/loading multiple VAE models.

---

### 4. Variational Autoencoder Implementation

* **Custom Layers:**

  * `SampleLayer`: Samples latent vectors using mean and log-variance.
  * `VAELossLayer`: Computes the total VAE loss (reconstruction + KL divergence).

* **Model Architecture:**

  * **Encoder:** Convolutional layers → Flatten → Dense layers for `z_mean` and `z_log_var`.
  * **Decoder:** Dense → Reshape → Conv2DTranspose layers to reconstruct images.
  * **VAE End-to-End:** Connect encoder and decoder, attach `VAELossLayer`.

* Saved architecture diagrams for each model.
    ![](train/vae_1_arch.png)

---

### 5. Model Training

* Trained the VAE on the training set and validated on the validation set.
* Plotted training history for:

  * Loss (train vs validation)
  * Learning rate over epochs
      ![](imgs/img_2.png)

---

### 6. Reconstruction Visualization

* Displayed **original vs reconstructed images** along with the difference image to assess reconstruction quality.
  ![](imgs/img_3.png)

---

### 7. Generating New Images

* Generated new images from random samples of the latent space using the decoder.
* Visualized the generated samples to demonstrate the generative ability of the VAE.
  ![](imgs/img_4.png)

---

### 8. Latent Space Visualization

* Encoded datasets into the latent space using the encoder.
* Applied **t-SNE** for dimensionality reduction to 2D.
* Plotted latent representations for train, validation, and test sets to visualize clustering by class.
  ![](imgs/img_5.png)
  ![](imgs/img_6.png)
  ![](imgs/img_7.png)

---

### 9. Saving Encoder and Decoder Models

* Saved the trained **encoder** and **decoder** models separately for future inference or generation tasks.

---

### 10. Notes

* The code uses **high batch size (512)** for faster training.
* Loss plots help monitor convergence.
* Latent space visualization shows how well the model separates digit classes in compressed space.

---

This workflow can be extended to other datasets or used as a foundation for experimenting with different latent dimensions, convolutional architectures, or regularization techniques.

---