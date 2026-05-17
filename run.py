import numpy as np
import torch

from config import CFG
from data.tabular import load_and_clean, prepare_tabular
from data.graph import build_inductive_graph
from data.images import (
    load_image_paths,
    split_image_paths,
    make_loader,
    KidneyCTDataset,
)
from models.gcn import train_gcn, cross_validate_gcn
from models.cnn import train_cnn
from models.fusion import (
    collect_val_features,
    train_fusion,
    fusion_predict,
    mc_dropout_predict,
)
from evaluate.metrics import evaluate_branch, ablation_table, plot_full_dashboard
from evaluate.xai import (
    generate_counterfactual,
    plot_gradcam,
    explain_gnn,
    plot_uncertainty,
)


def run_full_pipeline(cfg=CFG):
    device = cfg.device
    print("=" * 70 + "\n  MULTIMODAL CKD DETECTION\n" + "=" * 70)

    # 1. TABULAR PREP
    df = load_and_clean(cfg.tabular_path)
    (
        X_tr,
        X_va,
        X_te,
        y_tr,
        y_va,
        y_te,
        scaler,
        imputer,
        col_means,
        feature_names,
        idx_tr,
        idx_va,
        idx_te,
    ) = prepare_tabular(df, cfg)
    print(f"  Split: train={len(y_tr)} val={len(y_va)} test={len(y_te)}")

    # 2. INDUCTIVE GRAPH
    train_data, val_data, test_data = build_inductive_graph(
        X_tr, y_tr, X_va, y_va, X_te, y_te, k=cfg.k_neighbors
    )

    # 3. GCN TRAIN + CV
    gcn_model, gcn_hist = train_gcn(train_data, val_data, cfg)
    X_all = np.vstack([X_tr, X_va, X_te])
    y_all = np.concatenate([y_tr, y_va, y_te])
    cv_df = cross_validate_gcn(X_all, y_all, cfg)

    # 4. GCN TEST EVAL
    gcn_model.eval()
    test_data = test_data.to(device)
    with torch.no_grad():
        out_te = gcn_model(test_data)
        gcn_probs = torch.exp(out_te[test_data.eval_mask])[:, 1].cpu().numpy()
        gcn_preds = out_te[test_data.eval_mask].argmax(1).cpu().numpy()
        _, gcn_emb = gcn_model(test_data, return_emb=True)
        gcn_emb_te = gcn_emb[test_data.eval_mask].detach().cpu().numpy()

    # 5. IMAGE PREP + CNN TRAIN
    all_paths = load_image_paths(cfg.image_root, cfg.max_images_per_class, cfg.seed)
    tr_img, va_img, te_img = split_image_paths(
        all_paths, cfg.val_size, cfg.test_size, cfg.seed
    )
    ld_tr = make_loader(tr_img, cfg.cnn_batch, train=True, size=cfg.img_size)
    ld_va = make_loader(va_img, cfg.cnn_batch, train=False, size=cfg.img_size)
    ld_te = make_loader(te_img, cfg.cnn_batch, train=False, size=cfg.img_size)
    cnn_model, cnn_hist = train_cnn(ld_tr, ld_va, cfg)

    # 6. CNN TEST EVAL
    cnn_model.eval()
    cp = []
    cd = []
    ct = []
    with torch.no_grad():
        for imgs, lbls in ld_te:
            imgs = imgs.to(device)
            out = cnn_model(imgs)
            cp.extend(torch.exp(out)[:, 1].cpu().tolist())
            cd.extend(out.argmax(1).cpu().tolist())
            ct.extend(lbls.tolist())
    cnn_probs = np.array(cp)
    cnn_preds = np.array(cd)
    y_te_img = np.array(ct)

    # 7. NOVELTY 1: CROSS-MODAL ATTENTION FUSION (embedding-level)
    print("\n  --- Novelty 1: Cross-Modal Attention Fusion ---")
    tab_val_emb, img_val_feat = collect_val_features(
        gcn_model, val_data, cnn_model, ld_va, cfg
    )
    fusion_model = train_fusion(tab_val_emb, img_val_feat, y_va, cfg)

    # Collect test embeddings for fusion (reuse from GCN eval, get h2)
    tab_te_emb = torch.FloatTensor(gcn_emb_te)

    cnn_model.eval()
    img_te_feats = []
    with torch.no_grad():
        for imgs, _ in ld_te:
            imgs = imgs.to(device)
            feat = cnn_model.forward_features(imgs).cpu()
            img_te_feats.append(feat)
    img_te_feat = torch.cat(img_te_feats, dim=0).mean(dim=0, keepdim=True)

    fusion_probs, fusion_preds = fusion_predict(fusion_model, tab_te_emb, img_te_feat)

    # 8. NOVELTY 2: MC DROPOUT UNCERTAINTY
    print("\n  --- Novelty 2: MC Dropout Uncertainty Quantification ---")
    mc_mean, mc_std, mc_preds = mc_dropout_predict(
        fusion_model, tab_te_emb, img_te_feat, n_iter=50
    )
    plot_uncertainty(mc_mean, mc_std, y_te, save_path="uncertainty_plot.png")
    uncertain_ratio = (mc_std > 0.1).mean()
    print(f"  Samples with high uncertainty (std>0.1): {uncertain_ratio:.1%}")

    # 9. NOVELTY 3: GNNEXPLAINER BIOMARKER IMPORTANCE
    print("\n  --- Novelty 3: GNNExplainer Biomarker Importance ---")
    gnn_importances = explain_gnn(
        gcn_model, test_data, feature_names, cfg, save_path="gnn_importance.png"
    )

    # 10. ABLATION TABLE + DASHBOARD
    results = {
        "Tabular GCN": evaluate_branch("Tabular GCN", y_te, gcn_preds, gcn_probs),
        "Image CNN": evaluate_branch("Image CNN", y_te_img, cnn_preds, cnn_probs),
        "Cross-Attn Fusion (Novelty 1)": evaluate_branch(
            "Cross-Attn Fusion", y_te, fusion_preds.astype(int), fusion_probs
        ),
    }
    ablation_table(results)
    plot_full_dashboard(results, embeddings=gcn_emb_te, y_test=y_te)

    # 11. XAI
    te_ds = KidneyCTDataset(te_img, train=False, size=cfg.img_size)
    ckd_i = next(i for i, (_, l) in enumerate(te_img) if l == 1)
    img_t, lbl = te_ds[ckd_i]
    cam = cnn_model.gradcam(img_t.to(device), class_idx=1)
    plot_gradcam(img_t, cam, lbl)

    generate_counterfactual(
        gcn_model, test_data, scaler, feature_names, patient_idx=0, cfg=cfg
    )

    print("\n  Outputs saved:")
    print("    results_dashboard.png  ablation_table.csv  cv_results.csv")
    print("    uncertainty_plot.png   gnn_importance.png  gradcam_example.png")
    print("    counterfactual_patient_0.csv")
    return gcn_model, cnn_model, fusion_model, results, cv_df


if __name__ == "__main__":
    run_full_pipeline()
