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
        self.pca = PCA(n_components=n_components)
        self.principal_components = self.pca.fit_transform(data_scaled)
        return self.pca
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
    
    def feature_importance(self):
        # Calculate feature-wise differences between outliers and the core points
        core_points = self.principal_components[self.clusters != -1]  # Non-outliers
        outliers = self.principal_components[self.clusters == -1]    # Outliers

        # For each outlier, find the closest core point and compute feature-wise differences
        feature_importance = []
        for outlier in outliers:
            differences = np.abs(core_points - outlier)
            mean_difference = np.mean(differences, axis=0)
            feature_importance.append(mean_difference)

        # Convert to DataFrame for better visualization
        feature_importance_df = pd.DataFrame(feature_importance, columns=[f"PC{i+1}" for i in range(core_points.shape[1])])

        # You can now examine the feature importance for each outlier
        print(feature_importance_df)
        
        
    def deconstruct_pca(self, pc_indices):
        """
        Deconstruct selected principal components back into the original feature space.

        Parameters:
        - pc_indices: List of integers representing which PCs (e.g., [0, 1] for PC1, PC2) to use for reconstruction.

        Returns:
        - DataFrame containing the reconstructed data in the original feature space.
        """
        # Check if the PCA model has been fit
        if self.pca is None:
            raise ValueError("PCA has not been performed yet. Run `perform_pca` first.")
        
        # Create a zero matrix for the inverse transformation, only fill the selected PCs
        selected_pcs = np.zeros_like(self.principal_components)
        selected_pcs[:, pc_indices] = self.principal_components[:, pc_indices]
        
        # Inverse transform to get data back in the original feature space
        reconstructed_data = self.pca.inverse_transform(selected_pcs)
        
        # Convert the reconstructed data back to a DataFrame for easier interpretation
        original_space_df = pd.DataFrame(reconstructed_data, columns=self.merged_df.columns[1:])  # Skip 'index' column
        
        return original_space_df

