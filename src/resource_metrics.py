"""Process-wide resource measurements, separate from numeric learner state."""
import sys

def resource_snapshot(device="cpu",reset_gpu=False):
    out={"process_peak_rss_bytes":None,"cuda_peak_allocated_bytes":None,"cuda_peak_reserved_bytes":None,
         "scope":"process lifetime RSS; CUDA allocator peak since reset, not learner-only memory"}
    try:
        import resource
        n=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out["process_peak_rss_bytes"]=int(n if sys.platform=="darwin" else n*1024)
    except (ImportError,OSError,ValueError):pass
    if str(device).startswith("cuda"):
        import torch
        if torch.cuda.is_available():
            if reset_gpu:torch.cuda.reset_peak_memory_stats(device)
            out["cuda_peak_allocated_bytes"]=int(torch.cuda.max_memory_allocated(device))
            out["cuda_peak_reserved_bytes"]=int(torch.cuda.max_memory_reserved(device))
    return out
