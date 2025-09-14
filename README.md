# BotBR

## Quick Start

### Mainly Dependencies:
```python
numpy                   1.22.4
pandas                  1.4.0
scikit-learn            1.0.2
scipy                   1.7.3
seaborn                 0.13.2
toad                    0.1.3
torch                   1.10.1
torch-cluster           1.5.9
torch-geometric         2.2.0
torch-scatter           2.0.9
torch-sparse            0.6.12
torch-spline-conv       1.2.1
torchmetrics            0.7.0
torchvision             0.11.2
```


### Dataset Preparation

- For TwiBot-20, visit the [TwiBot-20 github repository](https://github.com/BunsenFeng/TwiBot-20).
- Download the dataset MGTAB from [this link](https://drive.google.com/uc?export=download&id=1gbWNOoU1JB8RrTu2a5j9KMNVa9wX72Fe).
- Place the downloaded file in the `Dataset` directory.

### Train and Test
You can run the following commands to train and test the model:

```bash
# For Twibot-20
python Twitter-GNN.py

# For MGTAB
python MGTAB-GNN.py
```


## Citation
If you find our work useful, please cite:

```
@inproceedings{lin2025botbr,
  title={BotBR: Social Bot Detection with Balanced Feature Fusion and Reliability-Enhanced Graph Learning},
  author={Lin, Qilong and Zhou, Jingya},
  booktitle={Proceedings of the 48th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages={392--402},
  year={2025}
}
```