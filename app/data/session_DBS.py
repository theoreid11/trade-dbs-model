# trade_clustering.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from kneed import KneeLocator

class SessionDBS:
    def __init__(self, csv_path, eps=1.0, min_samples=5):
        self.df = pd.read_csv(csv_path)
        self.eps = eps
        self.min_samples = min_samples
        self.pca = None
        self.principal_components = None
        self.clusters = None

    def preprocess_data(self):
        # Drop non-numeric columns except userId
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        self.data = self.df[numeric_cols]
        self.user_ids = self.df['userId']

    def perform_pca(self, n_components=10):
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(self.data)
        self.pca = PCA(n_components=n_components)
        self.principal_components = self.pca.fit_transform(data_scaled)
        return self.pca

    def determine_optimal_eps(self):
        neighbors = NearestNeighbors(n_neighbors=self.min_samples)
        neighbors_fit = neighbors.fit(self.principal_components)
        distances, _ = neighbors_fit.kneighbors(self.principal_components)
        distances = np.sort(distances[:, -1], axis=0)
        kneedle = KneeLocator(range(len(distances)), distances, S=1.0, curve="convex", direction="increasing")
        self.eps = distances[kneedle.elbow] if kneedle.elbow is not None else self.eps
        return self.eps

    def run_dbscan(self):
        dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit(self.principal_components)
        self.clusters = dbscan.labels_
        self.df['Cluster'] = self.clusters
        return dbscan

    def get_outliers(self):
        return self.df[self.df['Cluster'] == -1]

    def get_cluster_mapping(self):
        return dict(zip(self.user_ids, self.clusters))

    def fit_model(self):
        self.preprocess_data()
        self.perform_pca()
        self.determine_optimal_eps()
        dbscan = self.run_dbscan()
        cluster_mapping = self.get_cluster_mapping()
        outliers = self.get_outliers()
        return {"clusters": cluster_mapping, "outliers": outliers}
