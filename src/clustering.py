"""Explicitly offline comparator adapters; not streaming learners."""
def offline(name,x,**params):
    from sklearn import cluster,mixture
    factories={
        "kmeans":cluster.KMeans,"minibatch_kmeans":cluster.MiniBatchKMeans,
        "dbscan":cluster.DBSCAN,"optics":cluster.OPTICS,
        "mean_shift":cluster.MeanShift,"birch":cluster.Birch,
        "agglomerative":cluster.AgglomerativeClustering,
        "spectral":cluster.SpectralClustering,
        "affinity_propagation":cluster.AffinityPropagation,
        "gmm":mixture.GaussianMixture,
        "bayesian_gmm":mixture.BayesianGaussianMixture,
    }
    if name not in factories: raise ValueError("Unknown offline baseline")
    model=factories[name](**params)
    return model.fit_predict(x)
