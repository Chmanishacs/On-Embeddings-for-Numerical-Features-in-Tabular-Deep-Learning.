# On-Embeddings-for-Numerical-Features-in-Tabular-Deep-Learning.

**Overview**:
Each number in a table is often read by neural networks as a single raw value. According to the study "On Embeddings for Numerical Features in Tabular Deep Learning" (2022), the network can learn more effectively if each number is first transformed into a richer form. This project is a small-scale test of that concept.
**Paper**: https://arxiv.org/abs/2203.05556

**Project Objective**:
This project's objective is to:
Use two tiny datasets to test the main idea.
I suggest and evaluate my own enhancement, known as multi-scale PLE.
Using the same parameters and numerous runs, fairly compare each approach.

**Datasets**:
Classification of breast cancer, as determined by AUC (greater is better).
Diabetes: regression, as determined by RMSE (lower is better).
Scikit-learn is included with both datasets, so no download is required.

**Methods**:
In plain MLP, the numbers enter the network unmodified. 
Every integer is transformed into cos and sin values at multiple frequencies through periodic embedding.
Piecewise-linear encoding, or PLE, divides each feature into bins according to its quantiles.
My concept for multi-scale PLE is to use 16 bins in addition to 4 bins.
Every model was run five times using various random seeds.

**Results**:
AUC for breast cancer (greater is better):
Basic MLP: 0.994
PLE: 0.988 
Periodic embedding: 0.986
My proposed multi-scale PLE is 0.987.
Diabetes (lower is preferable, RMSE):
Periodic embedding: 68.1 
PLE: 59.1 
Plain MLP: 57.8 
Multi-scale PLE (my concept): 59.3

**Conclusion**:
On both datasets, the simple MLP did the best. On these tiny datasets, the embeddings did not increase accuracy. Standard PLE was not improved by my multi-scale PLE.

**Files**:
Embeddings_project .ipynb: the primary notebook; 
results/summary.csv: the results table; 
results/comparison.png: the necessary results
 chart.txt: installed packages

**How to Run**:
Use pip install -r requirements.txt to install packages.
Launch the"embeddings_project.ipynb
Click "Run All." Less than a minute is needed.

**Limitations**:
The periodic embedding is made simpler by having set frequencies rather than learned ones.
The results might not be applicable to other data because just two small datasets were used.

