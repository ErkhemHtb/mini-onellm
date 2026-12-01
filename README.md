# Mini OneLLM — réimplémentation pédagogique

Version miniature de l'architecture **OneLLM**, en PyTorch, sur deux modalités (image et audio).

Le but n'est pas d'obtenir un bon modèle, mais de montrer concrètement **l'architecture, la fonction de perte et
le déroulement de l'entraînement** décrits dans l'article, avec un script qui tourne en quelques secondes sur CPU.

> **Article** : Jiaming Han et al., *OneLLM: One Framework to Align All Modalities with Language*, CVPR 2024.
> [arXiv:2312.03700](https://arxiv.org/abs/2312.03700)

La présentation du projet est disponible dans [`slides/OneLLM.pdf`](slides/OneLLM.pdf).

---

## Architecture

```text
signal (image ou audio)
   │
   ▼
Tokenizer propre à la modalité        Conv2d : découpe le signal en patchs → L tokens
   │
   ▼
Encodeur universel (gelé)             partagé par toutes les modalités
   │
   ▼
UPM — Universal Projection Module     K experts + un routeur par modalité
   │                                  + N tokens de modalité appris (q_m)
   ▼                                  → sort toujours N tokens, quel que soit L
Projection linéaire D_ENC → D_LLM
   │
   ▼
LLM (décodeur causal)                 [N tokens de modalité] + [tokens de texte] → token suivant
```

Le cœur de l'article est l'**UPM**. Les tokens de modalité sont placés devant les tokens du signal, puis passent
dans K experts (des blocs transformer). Pour chaque token, le routeur de la modalité donne un poids par expert
(softmax, équation 2), et la sortie est la somme des experts pondérée par ces poids (équation 1). Seuls les
N tokens de modalité sont gardés en sortie.

Formes des tenseurs pour un batch de 8 (affichées au lancement du script) :

| Étape | Image | Audio |
|---|---|---|
| Signal | (8, 3, 32, 32) | (8, 1, 16, 64) |
| Après le tokenizer | (8, 16, 64) | (8, 45, 64) |
| Poids du routeur | (8, 20, 3) | (8, 49, 3) |
| Sortie de l'UPM | (8, 4, 64) | (8, 4, 64) |
| Après la projection | (8, 4, 96) | (8, 4, 96) |
| Logits du LLM | (8, 10, 50) | (8, 10, 50) |

Les deux modalités produisent des séquences de longueurs différentes (16 et 45 tokens), mais l'UPM les ramène
toutes les deux à 4 tokens.

---

## Différences avec l'article

| | Article | Cette démo |
|---|---|---|
| Encodeur universel | CLIP ViT-L pré-entraîné (dim. 1024) | Petit transformer à poids aléatoires (dim. 64) |
| LLM | LLaMA2-7B (dim. 4096, vocabulaire 32 000) | Petit transformer causal (dim. 96, vocabulaire 50) |
| Modalités | 8 | 2 (image, audio) |
| Tokens de modalité N | 30 | 4 |
| Experts K | 3 | 3 |
| Patchs image | 14×14 | 8×8 |
| Patchs audio | noyau 16, pas 10 | noyau 8, pas 4 (patchs qui se chevauchent aussi) |
| Données | Jeux de données réels | Signaux synthétiques générés par classe |

**Couche de projection.** Pour passer de la dimension de l'encodeur à celle du LLM (1024 → 4096 dans
l'article), une projection linéaire est nécessaire. L'article ne la décrit pas explicitement ; elle est ajoutée
ici (`OneLLM.proj`).

**Données synthétiques.** Chaque exemple appartient à une classe : le signal est un motif propre à la classe plus
du bruit, et le texte est une suite de tokens propre à la classe. Il existe donc un vrai lien entre signal et
texte, ce qui permet à la perte de diminuer.

---

## Entraînement

La fonction objectif est l'**entropie croisée sur le token suivant**. Les N positions des tokens de modalité
n'ont pas de cible, et les positions marquées `-100` sont ignorées.

L'entraînement suit les phases de l'article (figure 2), avec AdamW (β = 0.9 / 0.95, weight decay 0.1) et un
warmup linéaire du taux d'apprentissage :

1. **Alignement, étape 1 — image seule.** Un seul expert est actif ; il joue le rôle du projecteur image P_I.
   On entraîne les tokenizers, l'UPM et la projection. Le LLM et l'encodeur sont gelés.
2. **Initialisation des experts.** P_I est copié dans les autres experts. Ils sont identiques au départ, mais le
   routeur leur attribue des poids différents : ils reçoivent donc des gradients différents et se spécialisent.
3. **Alignement, étape 2 — audio + rejeu des images.** À chaque itération, on prend un batch de chaque modalité,
   pour que les données image restent vues autant que les nouvelles données audio.
4. **Instruction tuning.** Seul le LLM est entraîné. Le texte est formé d'un prompt fixe suivi de la réponse ;
   le prompt est masqué pour que la perte ne porte que sur la réponse.

L'encodeur universel reste gelé pendant toutes les phases.

---

## Lancer le projet

Prérequis : Python 3.10 ou plus récent.

```bash
pip install -r requirements.txt
python demo.py
```

Le script s'exécute en quelques secondes sur CPU. Extrait de la sortie :

```text
phase 1, étape 1 : alignement image seule (un seul expert = P_I)
[alignment] paramètres entraînables : 181926 / 525464
epoch 1/3 - 8 itérations - loss moyenne : 4.044
epoch 3/3 - 8 itérations - loss moyenne : 3.442

phase 1, étape 2 : audio + rejeu des images
epoch 1/3 - 8 itérations - loss moyenne : 3.703
epoch 3/3 - 8 itérations - loss moyenne : 3.292

phase 2 : instruction tuning (on n'entraîne que le llm)
[instruction] paramètres entraînables : 239474 / 525464
epoch 1/3 - 8 itérations - loss moyenne : 3.118
epoch 3/3 - 8 itérations - loss moyenne : 0.430
```

La perte de départ (≈ 4) correspond à une prédiction au hasard sur 50 mots (ln 50 ≈ 3,9). Elle baisse pendant
l'alignement, puis chute pendant l'instruction tuning, où le LLM apprend à produire la légende de chaque classe.

---

## Limites

- Données aléatoires et modèle minuscule : les chiffres n'ont aucune valeur de comparaison avec l'article.
- L'encodeur n'est pas pré-entraîné : dans l'article, c'est CLIP qui apporte des représentations utiles.
- Pas d'évaluation sur un jeu de test ni de génération de texte.

---

## Contexte

Projet réalisé dans le cadre du cours de **Machine Learning** du Master 2.
