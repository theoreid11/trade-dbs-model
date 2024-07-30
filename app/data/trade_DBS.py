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

class TradeDBS:
    def __init__(self, csv_path, eps=12, min_samples=50):
        self.df = pd.read_csv(csv_path)
        self.merged_df = None
        self.principal_components = None
        self.clusters = None
        self.eps = eps
        self.min_samples = min_samples

    def preprocess_data(self):
        created = self.df.groupby(['userId', 'itemName'])['quantity'].sum().unstack(fill_value=0)
        reduced = self.df.groupby(['otherId', 'itemName'])['quantity'].sum().unstack(fill_value=0)
        created.columns = [f"{col}_created" for col in created.columns]
        reduced.columns = [f"{col}_reduced" for col in reduced.columns]
        self.merged_df = created.merge(reduced, left_index=True, right_index=True, how='outer').fillna(0)
        self.merged_df = self.merged_df.reset_index()

    def perform_pca(self, n_components=50):
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(self.merged_df.drop(columns=['index']))
        pca = PCA(n_components=n_components)
        pca.fit(data_scaled)
        """eigenvalues = pca.explained_variance_
        
        # Parallel Analysis
        def parallel_analysis(data, n_components, n_simulations=100):
            np.random.seed(0)
            n_samples, n_features = data.shape
            random_eigenvalues = np.zeros((n_simulations, n_components))

            for i in range(n_simulations):
                random_data = np.random.normal(size=(n_samples, n_features))
                pca_random = PCA(n_components=n_components)
                pca_random.fit(random_data)
                random_eigenvalues[i, :] = pca_random.explained_variance_

            mean_random_eigenvalues = random_eigenvalues.mean(axis=0)
            return mean_random_eigenvalues

        mean_random_eigenvalues = parallel_analysis(data_scaled, n_components)
        # Determine number of components to keep
        n_components_to_keep = np.sum(eigenvalues > mean_random_eigenvalues)

        # Perform PCA with the optimal number of components
        pca = PCA(n_components=n_components_to_keep)"""
        self.principal_components = pca.fit_transform(data_scaled)
        return pca


    def determine_optimal_eps(self):
        neighbors = NearestNeighbors(n_neighbors=self.min_samples)
        neighbors_fit = neighbors.fit(self.principal_components)
        distances, indices = neighbors_fit.kneighbors(self.principal_components)

        distances = np.sort(distances[:, -1], axis=0)


        # Use KneeLocator to find the elbow point
        kneedle = KneeLocator(range(len(distances)), distances, S=1.0, curve="convex", direction="increasing")
        self.eps = distances[kneedle.elbow]
        
        return self.eps
    def run_dbscan(self):
        dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit(self.principal_components)
        self.clusters = dbscan.labels_
        self.merged_df['Cluster'] = self.clusters
        return dbscan
    def get_outliers(self,dbscan):
        core_sample_indices = dbscan.core_sample_indices_
        outliers = self.merged_df[self.merged_df['Cluster'] == -1]
        core_samples_mask = np.zeros_like(self.clusters, dtype=bool)
        core_samples_mask[core_sample_indices] = True
        core_points = self.principal_components[core_samples_mask]

        outlier_distances = {}
        for index, outlier in outliers.iterrows():
            distances = np.linalg.norm(core_points - self.principal_components[index], axis=1)
            outlier_distances[outlier['index']] = np.min(distances)

        return outlier_distances

    def get_cluster_mapping(self):
        return dict(zip(self.merged_df['index'], self.merged_df['Cluster']))

    def fit_model(self):
        self.preprocess_data()
        self.perform_pca()
        self.eps = self.determine_optimal_eps()

        dbscan = self.run_dbscan()
        cluster_mapping = self.get_cluster_mapping()
        outliers = self.get_outliers(dbscan)
        return {"clusters": cluster_mapping, "outliers": outliers}