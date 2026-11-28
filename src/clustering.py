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
    if name in ("robust_lrr","hypergraph_clustering"):
        from . import grid_subspace
        return getattr(grid_subspace,name)(x,**params)
    if name in ("proclus","chameleon"):
        from . import projected_graph_clustering
        return getattr(projected_graph_clustering,name)(x,**params)
    from .advanced_cluster_controls import ALGORITHMS as ADVANCED
    if name in ADVANCED:return ADVANCED[name](x,**params)
    from .graph_blocks import ALGORITHMS as BLOCKS
    if name in BLOCKS:return BLOCKS[name](x,**params)
    from .manifold_controls import ALGORITHMS as MANIFOLD
    if name in MANIFOLD:return MANIFOLD[name](x,**params)
    if name=="ridge_subspace":
        from .manifold_controls import low_rank_subspace
        return low_rank_subspace(x,**params)
    from .hierarchy_baselines import ALGORITHMS as HIERARCHY
    if name in HIERARCHY:return HIERARCHY[name](x,**params)
    from .baselines import ALGORITHMS
    if name in ALGORITHMS: return ALGORITHMS[name](x,**params)
    from .extra_baselines import ALGORITHMS as EXTRA
    if name in EXTRA:return EXTRA[name](x,**params)
    if name in ("student_t_mixture","mixture_factor_analyzers","mixture_ppca"):
        from . import robust_mixtures
        return getattr(robust_mixtures,name)(x,**params)
    if name in ("iic_vectors","scan_vectors","deepcluster_vectors"):
        from .deep_cluster_controls import ALGORITHMS as DEEP
        return DEEP[name](x,**params)
    if name in ("swav_vectors","vade_vectors"):
        from . import deep_mixture_controls
        return getattr(deep_mixture_controls,name)(x,**params)
    if name in ("dp_gibbs_offline","dp_split_merge_offline"):
        from . import collapsed_partition
        return getattr(collapsed_partition,name)(x,**params)
    if name in ("hdp_hmm","sticky_hdp_hmm","infinite_hsmm"):
        from . import slice_temporal
        return getattr(slice_temporal,name)(x,**params)
    if name in ("temporal_mixture","hdp_hmm_weak_limit","sticky_hdp_hmm_weak_limit"):
        from . import blocked_temporal
        return getattr(blocked_temporal,name)(x,**params)
    if name=="dp_factor_model":
        from .factor_partition import dp_factor_model
        return dp_factor_model(x,**params)
    if name in ("distance_dependent_crp","dp_student_offline"):
        from . import dependent_partition
        return getattr(dependent_partition,name)(x,**params)
    if name=="hdp_window_gibbs":
        from .hdp_gibbs import hdp_window_gibbs
        return hdp_window_gibbs(x,**params)
    if name in ("dec","idec"):
        from . import deep_baselines
        return getattr(deep_baselines,name)(x,**params)
    if name=="hdbscan":
        try:
            from sklearn.cluster import HDBSCAN
        except ImportError:
            from hdbscan import HDBSCAN
        return HDBSCAN(**params).fit_predict(x)
    if name not in factories: raise ValueError("Unknown offline baseline")
    model=factories[name](**params)
    return model.fit_predict(x)
