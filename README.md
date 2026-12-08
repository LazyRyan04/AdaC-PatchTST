# AdaC-PatchTST
Final Project for ECE 4990 Deep Learning

This is the repository for AdaC-PatchTST. 
AdaC-PatchTST is a modification of PatchTST. It utilizes PatchTST's channel independence, but also uses a cross-channel Transformer and Adaptive Fusion to capture cross-channel dependencies. 

The dataset can be found at the publicly shared Google Drive folder: [Autoformer](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy).
This dataset was used for PatchTST and was originally used for AutoFormer.

How to train the model:
1) Download the files in the GitHub repo and the dataset from the Google Drive link (provided above). From the Google Drive link, the datasets inside the folders _electricity_, _illness_, _traffic_, _weather_, and _Ett-small_ can be downloaded and used with this model.
2) Go to the folder _Adac-PatchTST/PatchTST_supervised_ (the directory was downloaded from here). The rest of the instructions are written such that the current working directory is _Adac-PatchTST/PatchTST_supervised_.
3) Install the requirements using ```pip install requirements.txt```
4) Create a folder _./dataset_ and put the _.csv_ files downloaded from the Google Drive Link in the directory.
5) Training scripts are in the _./scripts_ folder. The script files (_.sh_) also contain the hyperparameters such as batch size, patch length, and stride.
6) To train the model: ```sh ./scripts/PatchTST/<dataset_name>.sh```  
   for example: I want to train the model using the ETTh1 dataset ```sh ./scripts/PatchTST/etth1.sh```
7) To change the number of layers and the number of attention heads of the cross-channel Transformer encoder, you can modify these hyperparameters in the file _./layers/PatchTST_backbone.py_ .
