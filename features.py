"""Train-only feature transformations for the manuscript's three RNA types."""
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


def build_cold_loc_features(tr, va, tek, locs_list):
    """严格训练内词表构建 RNALocate 亚细胞定位多热编码与独立可用标记 a_i（冷启动/正常通用）。"""
    vocab = sorted({loc for i in tr for loc in locs_list[i]})
    v2j = {v: j for j, v in enumerate(vocab)}

    def encode_loc(idxs):
        mat = np.zeros((len(idxs), len(vocab) + 1), dtype=np.float32)
        for row_i, idx in enumerate(idxs):
            ls = locs_list[idx]
            if ls:
                mat[row_i, 0] = 1.0
                for v in ls:
                    j = v2j.get(v)
                    if j is not None:
                        mat[row_i, j + 1] = 1.0
        return mat

    return encode_loc(tr), encode_loc(va), encode_loc(tek)

def build_doc_svd(tr, va, te, docs_list, n_comp=32, seed=20261210):
    tr_docs = [" ".join(docs_list[i]) for i in tr]
    va_docs = [" ".join(docs_list[i]) for i in va]
    te_docs = [" ".join(docs_list[i]) for i in te]
    vec = TfidfVectorizer(tokenizer=str.split, preprocessor=None, token_pattern=None, lowercase=False, binary=True, min_df=2)
    xt = vec.fit_transform(tr_docs)
    xv = vec.transform(va_docs)
    xe = vec.transform(te_docs)
    rank = min(n_comp, max(1, xt.shape[1] - 1), len(tr) - 1)
    svd = TruncatedSVD(n_components=rank, n_iter=4, random_state=seed).fit(xt)
    etr, eva, ete = svd.transform(xt), svd.transform(xv), svd.transform(xe)
    sc = StandardScaler().fit(etr)
    etr = np.clip(sc.transform(etr), -5, 5).astype(np.float32)
    eva = np.clip(sc.transform(eva), -5, 5).astype(np.float32)
    ete = np.clip(sc.transform(ete), -5, 5).astype(np.float32)
    etr[[len(docs_list[i]) == 0 for i in tr]] = 0.0
    eva[[len(docs_list[i]) == 0 for i in va]] = 0.0
    ete[[len(docs_list[i]) == 0 for i in te]] = 0.0
    if rank < n_comp:
        pad = n_comp - rank
        etr = np.c_[etr, np.zeros((len(tr), pad), dtype=np.float32)]
        eva = np.c_[eva, np.zeros((len(va), pad), dtype=np.float32)]
        ete = np.c_[ete, np.zeros((len(te), pad), dtype=np.float32)]
    return etr, eva, ete

def build_pathway_svd(tr_idx, va_idx, te_idx, paths_list, seed=0, n_comp=32):
    tr_docs = [" ".join(paths_list[i]) for i in tr_idx]
    va_docs = [" ".join(paths_list[i]) for i in va_idx]
    te_docs = [" ".join(paths_list[i]) for i in te_idx]
    cnt_tr = np.log1p([len(paths_list[i]) for i in tr_idx]).astype(np.float32)[:, None]
    cnt_va = np.log1p([len(paths_list[i]) for i in va_idx]).astype(np.float32)[:, None]
    cnt_te = np.log1p([len(paths_list[i]) for i in te_idx]).astype(np.float32)[:, None]

    vec = TfidfVectorizer(min_df=3, max_features=2000, token_pattern=r"[^\s]+")
    try:
        M_tr = vec.fit_transform(tr_docs)
        M_va = vec.transform(va_docs)
        M_te = vec.transform(te_docs)
        nc = min(n_comp, M_tr.shape[1] - 1, M_tr.shape[0] - 1)
        if nc >= 2:
            svd = TruncatedSVD(n_components=nc, random_state=seed)
            Z_tr = svd.fit_transform(M_tr).astype(np.float32)
            Z_va = svd.transform(M_va).astype(np.float32)
            Z_te = svd.transform(M_te).astype(np.float32)
            return np.c_[cnt_tr, Z_tr], np.c_[cnt_va, Z_va], np.c_[cnt_te, Z_te]
    except ValueError:
        pass
    return cnt_tr, cnt_va, cnt_te

def projected_view(matrix, roles, dim, seed):
    scaler = StandardScaler().fit(matrix[roles[0]])
    arrays = [np.clip(scaler.transform(matrix[idx]), -5, 5).astype(np.float32)
              for idx in roles]
    reducer = PCA(n_components=dim, random_state=seed).fit(arrays[0])
    return [reducer.transform(array).astype(np.float32) for array in arrays]


def build_features(kind, views, annotations, train, validation, test, y_train, seed):
    """Return split-aligned matrices from pre-extracted, row-aligned feature views."""
    roles = (train, validation, test)
    location = build_cold_loc_features(*roles, annotations["locs"])
    if kind == "circ":
        spectrum = projected_view(views["X_k34"], roles, 24, seed)
        host = projected_view(views["X_rbp_hs"], roles, 24, seed)
        exon = projected_view(views["X_rbp_ex"], roles, 12, seed)
        go = build_doc_svd(*roles, annotations["go_docs"], n_comp=24, seed=seed)
        mir = build_doc_svd(*roles, annotations["mir_host_docs"], n_comp=24, seed=seed+1)
        pathway = build_pathway_svd(*roles, annotations["pw_docs"], n_comp=16, seed=seed)
        tables = [np.column_stack((spectrum[i], views["X_genomic"][ids],
                  views["X_gtex"][ids], location[i], views["X_rbp_st"][ids],
                  host[i], exon[i], views["X_enc_mir"][ids], mir[i],
                  views["X_go_stats"][ids], go[i], pathway[i]))
                  for i, ids in enumerate(roles)]
        if tables[0].shape[1] <= 140:
            return tables
        forest = RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1)
        forest.fit(tables[0], y_train)
        chosen = np.sort(np.argsort(-forest.feature_importances_, kind="stable")[:140])
        return [table[:, chosen] for table in tables]
    if kind not in ("mi", "lnc"):
        raise ValueError("kind must be circ, mi or lnc")
    projected = [projected_view(views[key], roles, dim, seed)
                 for key, dim in (("mean_emb",48),("max_emb",32),("std_emb",32))]
    extra = views["seed" if kind == "mi" else "ce"]
    return [np.column_stack((views["seq"][ids], *(view[i] for view in projected),
                             location[i], extra[ids])) for i, ids in enumerate(roles)]
