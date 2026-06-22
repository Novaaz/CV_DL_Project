#!/bin/bash
curl -L -o data/raw/dataset.zip\
  https://www.kaggle.com/api/v1/datasets/download/diegospaziani/indoor-climbing-gym-hold-classification-dataset
unzip -o data/raw/dataset.zip -d data/raw/
rm data/raw/dataset.zip
rm -rf data/raw/Raw_Dataset data/raw/Synthetic_Dataset