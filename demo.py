# mini OneLLM pour la démo (article : OneLLM, Han et al.)
# petites dimensions, données aléatoires et seulement 2 modalités (image et audio)
# le but n'est pas d'avoir un bon modèle mais de montrer l'archi, la loss et comment se passe l'entraînement

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

torch.manual_seed(0)

# dimensions réduites, entre parenthèses les valeurs du papier
D_ENC = 64        # taille des tokens dans l'encodeur (1024 pour clip vit-l)
D_LLM = 96        # taille des embeddings du llm (4096 pour llama2-7b)
N_MOD_TOKENS = 4  # nb de tokens de modalité q_m (30)
K_EXPERTS = 3     # nb d'experts dans l'upm (3)
VOCAB = 50        # taille du vocabulaire (32000)
PAD = -100        # valeur ignorée par la cross entropy


# petite fonction pour créer une pile de blocs transformer (sans dropout pour simplifier)
def transformer(d, n_layers):
    layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=4 * d, dropout=0.0,
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)


# tokenizer image : une seule conv2d qui découpe l'image en patchs 8x8 (14x14 dans le papier)
class ImageTokenizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, D_ENC, kernel_size=8, stride=8)

    def forward(self, x):
        # x : (B, 3, 32, 32) -> (B, D, 4, 4)
        x = self.conv(x)
        # on aplatit la grille 4x4 en une suite de 16 tokens : (B, 16, D)
        return x.flatten(2).transpose(1, 2)


# tokenizer audio : pareil mais sur le spectrogramme, avec un stride plus petit que le kernel
# donc les patchs se chevauchent (dans le papier k=16 et s=10)
class AudioTokenizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, D_ENC, kernel_size=8, stride=4)

    def forward(self, x):
        # x : (B, 1, 16, 64) -> (B, D, 3, 15)
        x = self.conv(x)
        # 3*15 = 45 tokens : (B, 45, D)
        return x.flatten(2).transpose(1, 2)


# encodeur universel : dans le papier c'est clip vit-l pré-entraîné, ici juste un petit transformer
# avec des poids aléatoires. il est partagé par toutes les modalités et il reste toujours gelé
class UniversalEncoder(nn.Module):
    def __init__(self, max_len=64):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, max_len, D_ENC) * 0.02)  # embeddings de position
        self.blocks = transformer(D_ENC, n_layers=2)

    def forward(self, x):
        # on ajoute la position puis on passe dans le transformer, la forme reste (B, L, D)
        return self.blocks(x + self.pos[:, :x.size(1)])


# upm = module de projection universel, c'est la partie principale du papier
# il contient K experts (des transformers), un routeur par modalité et les tokens de modalité q_m
class UniversalProjectionModule(nn.Module):
    def __init__(self, modalities):
        super().__init__()
        self.experts = nn.ModuleList([transformer(D_ENC, n_layers=1) for _ in range(K_EXPERTS)])
        # le routeur est un petit mlp qui donne un score par expert pour chaque token
        self.routers = nn.ModuleDict({m: nn.Sequential(nn.Linear(D_ENC, D_ENC), nn.GELU(),
                                                       nn.Linear(D_ENC, K_EXPERTS)) for m in modalities})
        # N tokens appris pour chaque modalité
        self.modality_tokens = nn.ParameterDict({m: nn.Parameter(torch.randn(N_MOD_TOKENS, D_ENC) * 0.02)
                                                 for m in modalities})
        # nb d'experts utilisés : à l'étape 1 on en met un seul, qui joue le rôle du projecteur image P_I
        self.n_active = K_EXPERTS

    def init_experts_from_first(self):
        # après l'étape 1 on copie l'expert image dans les autres experts (comme dans le papier)
        # au début ils sont identiques, mais le routeur leur donne des poids différents
        # donc ils reçoivent des gradients différents et finissent par se séparer
        for expert in self.experts[1:]:
            expert.load_state_dict(self.experts[0].state_dict())
        self.n_active = K_EXPERTS

    def forward(self, x, modality):
        # on recopie les tokens de la modalité pour chaque exemple du batch : (B, N, D)
        q = self.modality_tokens[modality].expand(x.size(0), -1, -1)
        # et on les colle devant les tokens du signal : (B, N+L, D)
        h = torch.cat([q, x], dim=1)
        # eq (2) : poids des experts = softmax de la sortie du routeur, pour chaque token : (B, N+L, K)
        w = self.routers[modality](h)[..., :self.n_active].softmax(dim=-1)
        # eq (1) : on passe h dans chaque expert puis on fait la somme pondérée par w
        outs = torch.stack([P(h) for P in self.experts[:self.n_active]], dim=-1)  # (B, N+L, D, K)
        y = (outs * w.unsqueeze(2)).sum(dim=-1)  # (B, N+L, D)
        # on garde seulement les N tokens de modalité : quelle que soit la longueur L on sort toujours N tokens
        return y[:, :N_MOD_TOKENS], w


# le llm : dans le papier c'est llama2-7b, ici un petit transformer avec un masque causal
# (chaque token ne peut regarder que les tokens d'avant, c'est ce qui en fait un décodeur)
class TinyLLM(nn.Module):
    def __init__(self, max_len=64):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, D_LLM)
        self.pos = nn.Parameter(torch.randn(1, max_len, D_LLM) * 0.02)
        self.blocks = transformer(D_LLM, n_layers=2)
        self.lm_head = nn.Linear(D_LLM, VOCAB)

    def forward(self, prefix, input_ids):
        # les tokens de modalité sont mis au début, puis le texte : (B, N+T, D_LLM)
        h = torch.cat([prefix, self.embed(input_ids)], dim=1)
        h = h + self.pos[:, :h.size(1)]
        mask = nn.Transformer.generate_square_subsequent_mask(h.size(1))
        h = self.blocks(h, mask=mask, is_causal=True)
        # un score pour chaque mot du vocabulaire à chaque position : (B, N+T, VOCAB)
        return self.lm_head(h)


# le modèle complet : tokenizer -> encodeur -> upm -> projection -> llm
class OneLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenizers = nn.ModuleDict({"image": ImageTokenizer(), "audio": AudioTokenizer()})
        self.encoder = UniversalEncoder()
        self.upm = UniversalProjectionModule(self.tokenizers.keys())
        # couche linéaire pour passer de D_ENC à D_LLM
        # le papier n'en parle pas mais il en faut forcément une (1024 -> 4096)
        self.proj = nn.Linear(D_ENC, D_LLM)
        self.llm = TinyLLM()

    def forward(self, signal, modality, input_ids):
        x = self.tokenizers[modality](signal)  # (B, L, D_ENC)
        x = self.encoder(x)
        q_bar, _ = self.upm(x, modality)  # (B, N, D_ENC)
        return self.llm(self.proj(q_bar), input_ids)  # (B, N+T, VOCAB)


# fonction objectif : cross entropy sur le token suivant
# logits : (B, N+T, V) et labels : (B, T), les positions à PAD ne comptent pas dans la loss
def objective(logits, labels):
    B = labels.size(0)
    N = logits.size(1) - labels.size(1)
    # pas de cible pour les N tokens de modalité, on met PAD
    targets = torch.cat([torch.full((B, N), PAD), labels], dim=1)  # (B, N+T)
    # décalage d'un cran : la sortie à la position t doit prédire le token t+1
    # donc on enlève la dernière position des logits et la première des cibles
    shift_logits = logits[:, :-1]
    shift_targets = targets[:, 1:]
    # cross_entropy attend du (nb_exemples, V), donc on aplatit batch et séquence
    return F.cross_entropy(shift_logits.reshape(-1, VOCAB), shift_targets.reshape(-1), ignore_index=PAD)


# choisit ce qu'on entraîne selon la phase (comme sur la fig. 2 du papier)
def set_stage(model, stage):
    # on gèle tout, l'encodeur (clip) ne sera jamais dégelé
    for p in model.parameters():
        p.requires_grad = False
    if stage == "alignment":
        # phase 1 : tokenizers + upm + projection, le llm reste gelé
        trainable = [model.tokenizers, model.upm, model.proj]
    elif stage == "instruction":
        # phase 2 : seulement le llm
        trainable = [model.llm]
    else:
        raise ValueError(stage)
    for module in trainable:
        for p in module.parameters():
            p.requires_grad = True
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[{stage}] paramètres entraînables : {n_train} / {n_total}")


# faux dataset : chaque exemple a une classe c
# le signal = un motif propre à la classe + du bruit, et le texte = une suite de tokens propre à la classe
# comme ça il y a un vrai lien entre le signal et le texte, et la loss peut baisser
class FakeDataset(Dataset):
    SHAPES = {"image": (3, 32, 32), "audio": (1, 16, 64)}

    def __init__(self, modality, task, n=64, n_classes=5, seed=0):
        g = torch.Generator().manual_seed(seed)
        shape = self.SHAPES[modality]
        templates = torch.randn(n_classes, *shape, generator=g)
        captions = torch.randint(0, VOCAB, (n_classes, 6), generator=g)
        classes = torch.randint(0, n_classes, (n,), generator=g)
        self.signals = templates[classes] + 0.5 * torch.randn(n, *shape, generator=g)
        if task == "caption":
            # alignement : le texte c'est juste la légende, on la prédit en entier
            self.input_ids = captions[classes]
            self.labels = self.input_ids.clone()
        else:
            # instruction : un prompt fixe (genre "décris ce signal") puis la réponse
            # on met PAD sur le prompt pour que la loss porte seulement sur la réponse
            prompt = torch.tensor([1, 2, 3, 4]).expand(n, -1)
            self.input_ids = torch.cat([prompt, captions[classes]], dim=1)
            self.labels = torch.cat([torch.full_like(prompt, PAD), captions[classes]], dim=1)

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, i):
        return self.signals[i], self.input_ids[i], self.labels[i]


# affiche la forme des tenseurs à chaque étape du forward
@torch.no_grad()
def print_shapes(model, signal, modality, input_ids):
    print("forward", modality)
    print("  signal :", tuple(signal.shape))
    x = model.tokenizers[modality](signal)
    print("  après le tokenizer :", tuple(x.shape))
    x = model.encoder(x)
    print("  après l'encodeur :", tuple(x.shape))
    q_bar, w = model.upm(x, modality)
    print("  poids du routeur :", tuple(w.shape))
    print("  sortie de l'upm :", tuple(q_bar.shape))
    prefix = model.proj(q_bar)
    print("  après la projection :", tuple(prefix.shape))
    logits = model.llm(prefix, input_ids)
    print("  logits du llm :", tuple(logits.shape))


def train(model, loaders, stage, epochs=3, lr=1e-3, warmup=4):
    set_stage(model, stage)
    # l'optimiseur ne reçoit que les paramètres qu'on entraîne
    params = [p for p in model.parameters() if p.requires_grad]
    # adamw avec les mêmes réglages que le papier
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    # warmup linéaire : le lr monte de 0 à lr pendant les premières itérations puis reste fixe
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda it: min(1.0, (it + 1) / warmup))

    for epoch in range(epochs):  # une epoch = on passe une fois sur tout le dataset
        total_loss = 0
        n_steps = 0
        # à chaque itération on prend un batch de chaque modalité (avec zip)
        # comme ça les anciennes données (image) sont revues autant que les nouvelles : c'est le rejeu
        for batches in zip(*loaders.values()):
            # 1. on remet les gradients à zéro, sinon ils s'additionnent d'une itération à l'autre
            optimizer.zero_grad()
            # 2. forward et calcul de la loss pour chaque modalité
            loss = 0
            for modality, (signal, input_ids, labels) in zip(loaders.keys(), batches):
                logits = model(signal, modality, input_ids)
                loss = loss + objective(logits, labels)
            loss = loss / len(batches)
            # 3. backward : pytorch calcule les gradients
            loss.backward()
            # 4. l'optimiseur met à jour les poids (seulement ceux qui ont requires_grad)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            n_steps += 1
        print(f"epoch {epoch + 1}/{epochs} - {n_steps} itérations - loss moyenne : {total_loss / n_steps:.3f}")


if __name__ == "__main__":
    BATCH_SIZE = 8  # 64 exemples / 8 = 8 itérations par epoch
    model = OneLLM()

    def loader(modality, task, seed):
        return DataLoader(FakeDataset(modality, task, seed=seed), batch_size=BATCH_SIZE, shuffle=True)

    # on regarde les formes : L change selon la modalité mais l'upm sort toujours N tokens
    for modality, seed in [("image", 0), ("audio", 1)]:
        signal, input_ids, _ = next(iter(loader(modality, "caption", seed)))
        print_shapes(model, signal, modality, input_ids)

    print("\nphase 1, étape 1 : alignement image seule (un seul expert = P_I)")
    model.upm.n_active = 1
    train(model, {"image": loader("image", "caption", 0)}, "alignment")

    print("\ncopie de P_I dans les autres experts")
    model.upm.init_experts_from_first()

    print("\nphase 1, étape 2 : audio + rejeu des images")
    train(model, {"image": loader("image", "caption", 0), "audio": loader("audio", "caption", 1)}, "alignment")

    print("\nphase 2 : instruction tuning (on n'entraîne que le llm)")
    train(model, {"image": loader("image", "instruction", 0), "audio": loader("audio", "instruction", 1)},
          "instruction")
