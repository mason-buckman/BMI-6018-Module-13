import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn import preprocessing
from sklearn.cluster import KMeans

data = pd.read_csv('diabetic_data.csv')

arrhythmia_cols = ['age', 'sex', 'height', 'weight', 'QRS_duration', 'PR_interval', 'QT_interval','T_interval', 'P_interval', 'QRS', 'T', 'P', 'QRST', 'J', 'heart_rate']
arrhythmia_data = pd.read_csv('arrhythmia.data', header=None).iloc[:, :15]
arrhythmia_data.columns = arrhythmia_cols

arrhythmia_data['BMI'] = arrhythmia_data['weight'] / ((arrhythmia_data['height']/100) ** 2) # Calculated a Body Mass Index (BMI) column
arrhythmia_data['heart_rate'] = pd.to_numeric(arrhythmia_data['heart_rate'], errors='coerce')  # Converted heart_rate to numeric, setting errors to NaN
arrhythmia_data = arrhythmia_data.replace('?', np.nan).dropna()  # Cleaned the data by replacing '?' with NaN and dropping NaN values
arrhythmia_data = arrhythmia_data.sort_values(by='BMI')
scaler = StandardScaler()
final_data_scaled = scaler.fit_transform(arrhythmia_data[['BMI', 'heart_rate']]) # This standardizes the data so that one column doesn't dominate due to scale

ssd = []
# Looping through a range of cluster sizes to create an elbow plot to determine the optimal number of clusters for Kmeans
for k in range(2, 9):
    kmeans_model = KMeans(n_clusters=k, n_init=50, random_state=31)
    kmeans_model.fit(final_data_scaled)
    ssd.append(kmeans_model.inertia_)
fig1, ax1 = plt.subplots(figsize=(10, 8))
ax1.plot(range(2, 9), ssd, color="blue", marker='o') # Created elbow method plot to help determine optimal number of clusters
plt.title('Elbow Method For Optimal K')
plt.xlabel('Number of clusters K')
plt.ylabel('Sum of squared distances (SSD)')

## From the elbow plot, it looks like 5-6 clusters is optimal for this data set, however it is not perfectly clear.
## I think one could argue that 3 clusters would work based on the shape of the elbow graph, but I will use 5 clusters for the final Kmeans analysis.
## I chose 5 clusters because it seems to best capture the spread of the data while still being a manageable number of clusters to analyze. Additionally, the SSD starts
## levelling off after 5 clusters indicating that additional clusters do not significantly improve the model.

kmeans_final = KMeans(n_clusters=5, n_init=50, random_state=31)
kmeans_final.fit(final_data_scaled)

final_data = scaler.inverse_transform(final_data_scaled) # Transforming BMI / Heart Rate data back to original scale
original_centroids = scaler.inverse_transform(kmeans_final.cluster_centers_) # Transforming centroids back to original scale
centroids_x = original_centroids[:, 0] # Pulling the x and y coordinates for the centroids for easy plotting
centroids_y = original_centroids[:, 1]
labels = kmeans_final.labels_

# Plotting the final clusters with the centroids marked as stars
fig2, ax2 = plt.subplots(figsize=(10, 8))
ax2.set_facecolor('#f2f2f2')
ax2.scatter(final_data[:, 0], final_data[:, 1], c=labels, cmap='hot', s=40, edgecolors='black')
ax2.scatter(centroids_x, centroids_y, marker='*', s=110, c=[0,1,2,3,4], cmap='hot', edgecolors='black', label='Centroids')
plt.title('KMeans Cluster Scatter Plot of BMI and Heart Rate')
plt.xlabel('BMI (kg/m²)')
plt.ylabel('Heart Rate (bpm)')
ax2.legend()

plt.show()

## The final plot shows 5 clusters of patients based on their Heart Rate and BMI. Each cluster's centroid is shown as a star filled with the clusters designated color.
## Plotting the centroids helps to visualize how certain sections of the data might actually behave like outliers, such as the Orange cluster with high BMI but low heart rate.
## One interesting takeaway from this analysis is that there seems to be a cluster of patients with lower-than-average BMI, but high heart rate (yellow cluster).
## Overall, this clustering analysis might help identify groups of patients who require different medical needs based on their BMI and heart rate. 
## Strickly speaking from a data science perspective, this analysis demonstrates how KMeans clustering can be used to identify data points with similar characteristics 
## as well as potential outliers in a dataset.