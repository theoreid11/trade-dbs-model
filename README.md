DBS trade model 


DBScan is a density based model which allows for clustering in non-spherical clusters. It is useful for outlier detection. This allows us to calculate the distance (here using Euclidean ) from each userId to their nearest cluster and identify the most anomalous users. 

The model input is a csv with columns itemName, otherId,quantity,reason,timestamp and userId. In preprocessing this is pivoted to a table with userId as the rows and each itemName has an itemName_created and an itemName_reduced column.  PCA is then performed on the dataset with n_components =36 (number of principal components). This was selected by performing parallel analysis in which random noise is generated  and the explained variance from each principle axis (ie the eigenvalues) are compared for the real data and the gaussian noise. The axes that show no more variance for the real data than the noise are dropped.  This is pre-calculated because  it has a runtime of  ~ 2 minutes , but could be changed to run on inference. The *min_samples* (the min. number of points to form a cluster) is set to 50 as we expect this to be the minimum size for trading clusters. An optimal *Eps* (cluster distance )  is calculated by calculating nearest neighbours and using  *kneed*  to locate the elbow point in the plot. The model returns a dictionary for clusters and a dictionary containing outlier distance to nearest cluster.



Files : 
main.py.  - set up API endpoints
trade_dbs.py  - model class
requirements.txt
Dockerfile