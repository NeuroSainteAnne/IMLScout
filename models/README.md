# Modèles

Placez ici les deux fichiers du modèle :

| Fichier | Contenu |
|---|---|
| `iml-scout-model.pth` | Réseau Inception v3 (PyTorch, modèle complet sauvegardé avec `torch.save`) |
| `iml-scout-quantilemodel.pkl` | Modèles de régression quantile (pickle scikit-learn), quantiles 1 à 999 ‰ |

Ils sont suivis par **Git LFS** (voir `.gitattributes` à la racine) :

```bash
git lfs install
git add models/iml-scout-model.pth models/iml-scout-quantilemodel.pkl
git commit -m "Ajout des modèles"
git push
```

Sans Git LFS, GitHub refuse les fichiers de plus de 100 Mo.
