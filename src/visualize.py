import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import pickle
import os

MODEL_PATH = "models/trained_matcher.pkl"
OUTPUT_PLOT_DIR = "plots"

def plot_feature_importance(matcher):
    if matcher.method != 'ranker' or not hasattr(matcher.model, 'feature_importances_'):
        print("Model không hỗ trợ xuất feature importance.")
        return

    from matcher import FEATURE_NAMES
    
    importances = matcher.model.feature_importances_
    indices = np.argsort(importances)

    plt.figure(figsize=(10, 8))
    plt.title('Tầm quan trọng của các đặc trưng (Feature Importance)')
    plt.barh(range(len(indices)), importances[indices], color='skyblue', align='center')
    plt.yticks(range(len(indices)), [FEATURE_NAMES[i] for i in indices])
    plt.xlabel('Trọng số đóng góp')
    plt.tight_layout()
    
    os.makedirs(OUTPUT_PLOT_DIR, exist_ok=True)
    plt.savefig(f"{OUTPUT_PLOT_DIR}/feature_importance.png")
    print(f"Đã lưu biểu đồ tại {OUTPUT_PLOT_DIR}/feature_importance.png")

def plot_mrr_results(results):
    labels = list(results.keys())
    values = list(results.values())

    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, values, color=['#4F81BD', '#C0504D', '#9BBB59'])
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, round(yval, 4), ha='center', va='bottom')

    plt.ylim(0, 1.1)
    plt.title('So sánh chỉ số MRR trên các tập dữ liệu')
    plt.ylabel('Điểm MRR')
    plt.savefig(f"{OUTPUT_PLOT_DIR}/mrr_comparison.png")
    print(f"Đã lưu biểu đồ tại {OUTPUT_PLOT_DIR}/mrr_comparison.png")



if __name__ == "__main__":
    # 1. Feature Importance
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            matcher = pickle.load(f)
            plot_feature_importance(matcher)
    
    # 2. MRR Results 
    mrr_data = {
        'Train': 0.9734,
        'Validation': 0.9538,
        'Test': 0.9441
    }
    plot_mrr_results(mrr_data)