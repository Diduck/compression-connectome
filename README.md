# Compression sans perte du connectome de la mouche (FlyWire v783)

**Résultat : le connectome complet de la drosophile tient dans 11 970 469 octets (≈ 11,97 Mo), soit 2,19 fois moins que le meilleur outil générique mesuré (brotli, 26,2 Mo).**

La décompression est vérifiée bit à bit. Le programme de décompression est compté dans la taille.

| | |
|---|---|
| Données | FlyWire v783 : 138 639 neurones, 15 091 983 connexions orientées, poids = nombre de synapses, signe (excitateur / inhibiteur) par neurone |
| Fichier compressé | 11 921 041 octets |
| Programme de décompression (compressé en xz, compté) | 49 428 octets |
| **Total** | **11 970 469 octets — 6,35 bits par connexion** |
| Vérification | aller-retour exact bit à bit (empreinte SHA-256 identique), juge automatique, décodage piégé dans un processus isolé, relecture du code |

---

## Pour les neurosciences : ce que la compression mesure sur le cerveau

Compresser au mieux un objet revient à **mesurer la quantité d'information nécessaire pour le décrire**. Pour y arriver, chaque régularité du câblage doit être trouvée et exploitée. Le travail de compression devient ainsi une mesure, chiffrée en bits, de ce qui est stéréotypé et de ce qui est propre à chaque individu. Chaque résultat ci-dessous est marqué *mesuré*, *estimé* ou *borne*.

### 1. Le câblage complet d'une mouche s'écrit en environ 12 Mo, moins que son génome
- **Mesuré :** 11,97 Mo, soit 6,35 bits par connexion, tout compris. Le génome de la drosophile (≈ 140 millions de paires de bases) pèse environ 35 Mo à 2 bits par base.
- Parmi ces 12 Mo, environ 390 Ko ne sont que de l'étiquetage : les identifiants FlyWire, attribués au hasard (§2).
- Ce résultat ne dit pas que le génome « code » ce câblage. Il fixe un ordre de grandeur, utile aux travaux sur le **goulot génomique**, c'est-à-dire la quantité d'information que le génome peut transmettre au câblage.

### 2. Programme d'espèce et individualité : un plancher autour de 9 à 10 Mo
- **Estimé.** Nous avons comparé 6 à 7 copies d'un même circuit : les deux hémisphères de FlyWire, de MaleCNS et de BANC, plus hemibrain, en nous limitant aux 4 468 types présents en un exemplaire de chaque côté.
- **Mesuré.** Coût d'une connexion de ces types quand on connaît déjà d'autres copies du circuit :

  | Copies connues | Bits par connexion |
  |---|---:|
  | aucune | 6,93 |
  | le jumeau de l'autre hémisphère | 4,50 |
  | 5 copies | 3,30 |
  | une infinité (extrapolé) | ≈ 2,95 |

- **Ce qui reste imprévisible** même avec une infinité de copies est le **câblage individuel**.
- **Mesuré :** le jumeau de la même mouche prédit mieux qu'une autre mouche. Il existe donc un effet propre à chaque individu, en plus du bruit aléatoire.
- **Borne démontrée** (programme linéaire) : au moins 1,85 bit par connexion pour la seule présence des connexions.
- **Conséquence (estimé) :** quelle que soit la méthode, environ 9 à 10 Mo semblent nécessaires pour une mouche donnée.
- **Mesuré :** environ 43 % des connexions de FlyWire n'ont pas d'équivalent dans MaleCNS au niveau des types.

### 3. Le codec redécouvre seul l'essentiel du « plan d'espèce »
- **Mesuré :** fournir au codec un modèle d'espèce appris sur d'autres mouches ne rapporte presque rien (≈ 0 Ko). Ses « fiches de rôle » apprises sur une seule mouche contiennent déjà environ 3/4 de ce que la référence apporte.
- **Mesuré :** sans les fiches de rôle, la position 3D des neurones ferait gagner 446 Ko ; avec elles, il ne reste que 130 Ko. Les rôles appris uniquement à partir des connexions encodent donc implicitement **l'essentiel de la géométrie** du cerveau.

### 4. Un neurone choisit combien de partenaires, puis lesquels presque au hasard
- **Mesuré :** sur la part « présence », 58 % des bits décrivent **combien** de partenaires un neurone a dans chaque type cellulaire, et 42 % **lesquels**.
- **Mesuré :** aucun quota. Le nombre de partenaires par type est **plus variable** que ce que prévoit un tirage indépendant, de 1,1 à 12 fois la variance. Il suit une loi binomiale négative, comme une urne de Pólya : chaque partenaire trouvé dans un type rend les suivants plus probables.
- **Mesuré :** la préférence individuelle d'un neurone porte sur le **nombre** de partenaires, pas sur la **taille** des synapses. Dans un même bloc neurone × type, les synapses ne sont qu'environ 13 % plus grosses ou plus petites qu'ailleurs, et la corrélation entre nombre et taille est d'environ ±0,04.
- **Mesuré :** l'écart individuel du nombre de partenaires est corrélé à celui du jumeau miroir (r ≈ 0,42) : l'individualité est en partie partagée entre les deux hémisphères.

### 5. Le « bruit » entre hémisphères n'est pas fait d'erreurs de reconstruction
- **Mesuré :** les connexions présentes d'un seul côté ne se concentrent ni sur les coupes abîmées, ni à certaines profondeurs, ni dans certaines régions : au plus 0,001 bit par désaccord.
- Seul un facteur de **complétude par neurone** ressort, lié à une branche manquante par exemple. Il représente environ 0,5 % du plancher.
- L'asymétrie mesurée est donc, pour l'essentiel, **biologique ou aléatoire**, et non un artefact de la reconstruction.

### 6. La force des synapses est surtout du bruit propre à chaque connexion
- **Estimé :** les poids sont codés à environ 90 % de leur plancher. La variance du logarithme du nombre de synapses entre hémisphères est la même dans les trois mouches (0,68 à 0,70).

### 7. Mouche et cortex de souris ne se ressemblent pas
- **Mesuré :** à méthode égale, le cortex de souris (MICrONS) se compresse nettement moins bien : ×1,62 contre ×2,0 à ×2,2 pour les mouches. Ses connexions réciproques sont rares (7 % contre 27 %), et 75 % de ses connexions n'ont qu'une synapse.
- **Mesuré :** chez la souris, ranger les neurones **par position** fait gagner (−99 Ko). Chez la mouche, le même rangement fait perdre (+0,66 Mo) : la mouche se câble **par type**, même entre neurones éloignés, et le cortex **par voisinage**.

### Limites
- Seuls les résultats marqués « mesuré » ou « borne » sont établis. Les estimations reposent sur des sous-ensembles (types à un exemplaire par côté, soit 6,5 % des connexions) puis sont extrapolées.
- Les types des autres mouches ont été partiellement mis en correspondance par ressemblance de connectivité.
- Ces résultats n'ont pas été relus par des pairs.

---

## 1. Comparaison avec les outils du marché

Toutes les mesures portent sur les mêmes données, mises sous la même forme canonique (`scripts/canon.py`).

| Méthode | Taille | Bits / connexion | Facteur |
|---|---:|---:|---:|
| Parquet distribué par FlyWire (7 colonnes) | 100,80 Mo | 53,4 | ×0,26 |
| CSV canonique brut | 233,49 Mo | 123,8 | ×0,11 |
| CSV + gzip -9 | 63,36 Mo | 33,6 | ×0,41 |
| CSV + xz -9e | 38,91 Mo | 20,6 | ×0,67 |
| Binaire CSR (écarts) + xz -9e, **sans les identifiants** | 26,92 Mo | 14,3 | ×0,97 |
| **Binaire CSR (écarts) + brotli -q11, sans les identifiants** (meilleur outil générique) | **26,21 Mo** | **13,9** | **×1** |
| Plancher d'un graphe aléatoire de même densité (Erdős–Rényi) + entropie des poids | 27,28 Mo | 14,5 | — |
| **Ce dépôt (`candidates/rans_v27`), identifiants + programme compris** | **11,97 Mo** | **6,35** | **×2,19** |

**La comparaison est en notre défaveur.** Le chiffre de brotli ne compte ni les identifiants des neurones ni le programme de décompression. Le nôtre compte les deux.

**Sur l'« état de l'art » :** nous n'avons trouvé aucun compresseur publié qui vise un connectome entier sans perte. Les compresseurs de graphes spécialisés, comme WebGraph pour les graphes du web, n'ont pas été mesurés ici. On s'attend à ce qu'ils fassent moins bien sur un cerveau, faute de connaître ses régularités biologiques. C'est une supposition, pas une mesure.

---

## 2. Où vont les octets

| Partie du fichier | Octets | Part |
|---|---:|---:|
| Présence des connexions (« qui est relié à qui », codée en écarts entre colonnes) | 6 567 705 | 55 % |
| Poids des connexions (nombre de synapses) | 4 080 042 | 34 % |
| Vecteurs latents (« fiche de rôle » de 16 nombres par neurone) | 538 563 | 4,5 % |
| Ordre des neurones (permutation) | 271 019 | 2,3 % |
| Identifiants FlyWire des neurones | 119 217 | 1,0 % |
| Appariement des jumeaux gauche / droite (σ) | 137 870 | 1,2 % |
| Degrés, étiquettes de type, grands poids, signes, en-têtes | ≈ 206 600 | 1,7 % |

**À elles deux, la permutation et les identifiants (≈ 390 Ko) sont du pur étiquetage.** Les numéros FlyWire ont été attribués pratiquement au hasard. Rien de ce que contient le graphe ne permet de les prédire, et la permutation coûte exactement log₂(N!) bits. Le format sans perte impose de les restituer à l'identique.

---

## 3. Les optimisations, une par une

Le codec est un **codeur entropique rANS** (codage arithmétique rapide) piloté par un **mélange de modèles probabilistes**. Chaque bit est prédit par plusieurs « experts », dont les avis sont combinés et réajustés en ligne. Le décodeur refait exactement les mêmes prédictions à partir de ce qu'il a déjà décodé, donc rien de plus n'est transmis. Le gain vient de la qualité des prédictions.

Voici ce que chaque famille d'idées a apporté, dans l'ordre où elle a été trouvée.

### 3.1 Représentation du graphe
- **Liste d'adjacence en écarts (CSR)** au lieu d'une table de paires. C'est le point de départ, déjà utilisé par les outils classiques.
- **Ordre des neurones optimisé** par regroupement des neurones aux connexions semblables, puis recherche locale. Les lignes voisines du tableau se ressemblent alors, et les écarts deviennent petits et prévisibles. ×1,28 → ×1,76 par rapport au départ.
- **Codage rANS adaptatif à contextes**, à la place de xz ou brotli.

### 3.2 Les régularités biologiques du cerveau
- **Copie des lignes voisines** : un neurone se connecte souvent aux mêmes partenaires que ses voisins dans l'ordre (8 lignes précédentes, popularité des colonnes).
- **Symétrie gauche / droite** : chaque neurone ou presque a un **jumeau** dans l'autre hémisphère, au câblage en miroir. L'appariement σ est transmis une fois, puis la ligne du jumeau sert de modèle. σ est lui-même codé comme un écart dans l'ordre, puisque les deux hémisphères y sont rangés en parallèle.
- **Types cellulaires** (environ 8 500 dans FlyWire) : un neurone se connecte surtout aux types que préfère son propre type. On utilise aussi une « rafale de type » : chaque partenaire trouvé dans un type rend les autres neurones de ce type plus probables.
- **Réciprocité** : si A → B existe, B → A est 5 fois plus probable que le hasard.
- **Colonnes répétées du système visuel** : leur adresse est prédite par leur position dans la colonne.

### 3.3 Les vecteurs latents (« rôles » appris)
- Chaque neurone reçoit **16 nombres appris**, sa fiche de rôle, et la probabilité d'une connexion i → j dépend du produit des fiches. C'est une factorisation de rang faible de la matrice de connexions, apprise sur ce cerveau.
- **Les fiches sont transmises** (≈ 539 Ko) et elles-mêmes **compressées comme une image** : chaque fiche est prédite à partir des précédentes, avec une précision adaptée au nombre de connexions du neurone.
- **Les fiches des deux jumeaux sont liées** : elles sont en miroir, avec 4 dimensions sur 16 de signe opposé.
- **Fiches réoptimisées sur le vrai coût du codec.** L'optimiseur ne vise pas une vraisemblance idéale. Il pondère chaque case par ce que le codec paie réellement, car certains écarts sont déjà presque gratuits grâce aux copies : c'est 5 % du coût théorique pour les petits écarts, 115 % pour les grands. Cette pondération fait gagner 27 Ko.
- **Réseau de neurones appris en ligne** (64 × 2), avec l'historique récent des erreurs de chaque ligne en entrée : il affine la prédiction du mélange.

### 3.4 Les poids (nombre de synapses)
- Une **loi binomiale négative** dont les paramètres sont prédits par :
  - un prédicteur linéaire sur les fiches de rôle ;
  - le poids de l'arête jumelle ;
  - les poids moyens par paire de types ;
  - les chemins à 2 pas déjà décodés ;
  - un expert « équipe », c'est-à-dire les neurones du même type déjà décodés.
- Les poids sont codés à environ 90 % de leur plancher estimé. Le bruit propre à chaque synapse domine.

### 3.5 Le reste du fichier
- **Identifiants** : on sépare leurs bits hauts, qui progressent régulièrement et sont codés en écarts adaptatifs, de leurs 8 bits bas, codés par rang « déplacé en tête ». 167 Ko → 119 Ko.
- **Degrés et signes** sont codés sachant ceux du jumeau et du type.
- **Le programme de décompression** est allégé, compressé en xz et compté dans le total, comme au prix Hutter.

### 3.6 Progression

| Étape | Taille | vs brotli |
|---|---:|---:|
| Départ, outils classiques (avec identifiants et code) | 28,59 Mo | ×0,92 |
| Ordre optimisé + rANS à contextes | 16,25 Mo | ×1,61 |
| Mélange de contextes (copie de lignes, popularité) | 14,70 Mo | ×1,78 |
| Jumeaux gauche/droite + vecteurs latents | 13,41 Mo | ×1,95 |
| Types partout, poids par paire de types | 12,68 Mo | ×2,07 |
| Réseau appris en ligne, rafale de type | 12,35 Mo | ×2,12 |
| Fiches de rôle réoptimisées (symétrie, 18 passes) | 12,02 Mo | ×2,18 |
| **Nouveau codage des identifiants (v27, version publiée)** | **11,97 Mo** | **×2,19** |

---

## 4. Limites connues

- **Plancher estimé d'environ 9 à 10 Mo.** On compare 6 à 7 copies du même circuit : les deux hémisphères de trois mouches (FlyWire, MaleCNS, BANC) et hemibrain. Elles montrent qu'une grande partie du câblage individuel reste imprévisible, même avec toutes les autres copies. Un facteur ×5 par rapport à brotli (5,2 Mo) paraît donc hors de portée dans ce cadre. C'est une estimation, pas une démonstration.
- **Le codec est réglé sur FlyWire**, et plusieurs constantes ont été choisies pour sa taille. Sur d'autres cerveaux, des versions génériques du même codec ont été mesurées avec des réglages adaptés, en ne comptant que les données. Le juge officiel de ce dépôt ne connaît que FlyWire :

| Cerveau | Connexions | brotli | Codec générique | Facteur |
|---|---:|---:|---:|---:|
| Mouche MaleCNS (Janelia 2025), avec types et jumeaux | 25,6 M | 41,7 Mo | 20,4 Mo | ×2,04 |
| Mouche MaleCNS, sans aucune annotation | 25,6 M | 41,7 Mo | 21,6 Mo | ×1,93 |
| Cortex de souris MICrONS (1 mm³) | 10,0 M | 13,2 Mo | 8,1 Mo | ×1,62 |

  Le cortex de souris se compresse moins bien. Les connexions réciproques y sont rares, la plupart des connexions n'ont qu'une seule synapse, et il n'y a pas de jumeau gauche / droite dans un fragment de 1 mm³.
- **Lenteur.** Sur une machine de 32 cœurs, l'encodage prend environ 45 minutes et le décodage environ 40 minutes. La vitesse n'était qu'un objectif secondaire.

---

## 5. Pistes explorées et non retenues (à ne pas refaire)

Toutes ces pistes ont été mesurées. Sauf mention contraire, le gain est mesuré dans le vrai codec, et non dans un modèle idéal. Une leçon revient souvent : **un gain mesuré « en idéal » fond, parfois de 90 %, une fois dans le codec**, parce que celui-ci sait déjà l'essentiel grâce aux copies, aux jumeaux et aux fiches de rôle.

### Données ou informations externes
| Idée | Résultat |
|---|---|
| Fournir gratuitement au modèle les lignées de développement, la position 3D, les neuropiles ou les sites présynaptiques | Gain brut (oracle) inférieur au coût de stockage de l'information : **perte nette** de 40 à 240 Ko selon l'information. Les fiches de rôle avaient déjà appris environ 75 % de la « carte » 3D. |
| Le « bruit » entre hémisphères vient-il d'erreurs de reconstruction localisées (coupes abîmées, profondeur, zone) ? | Non : au plus 0,001 bit par désaccord. Seule une « complétude » par neurone ressort, pour 0 à 10 Ko. |
| Historique des identifiants FlyWire comme horloge de relecture | Ne prédit rien. |
| Permutation / identifiants prédits par le type, la position, le jumeau, les voisins | Rien : la permutation est exactement à log₂(N!). |

### Référence d'espèce (une « mouche type » connue du décodeur)
| Idée | Résultat |
|---|---|
| Modèle d'espèce compact (consensus de 2 mouches au moins) | ≈ 0 dans le codec : il redécouvre environ 3/4 du plan d'espèce tout seul. |
| Fiche de rôle reprise de l'homologue d'une autre mouche (hybride par neurone) | −0,13 bit/connexion en modèle idéal, mais +1,4 Ko dans le vrai codec. Seuls 2 à 3 % des neurones choisissent l'ancre. |
| Modèle pré-entraîné sur MaleCNS + BANC | Démarrage plus rapide seulement ; l'écart se referme avec l'entraînement (0 à 30 Ko). |
| Appariement neurone à neurone entre individus | +21 Ko au mieux. |
| Collection des 4 cerveaux dans un seul fichier | −4,4 % en modèle par blocs, soit environ −0,4 à −0,65 Mo sur la collection (pas sur FlyWire seul). |

### Modélisation de la présence
| Idée | Résultat |
|---|---|
| Quotas : un neurone prendrait exactement k partenaires par type | Faux : les comptes sont **plus** variables que prévu (1,1 à 12 fois la variance). |
| Modéliser d'abord « combien de partenaires par type », puis « lesquels » | « Combien » passe de 2,10 à 1,90 bit/connexion en idéal. Dans le codec, la « rafale de type » existante captait déjà l'effet : −5 à −7 Ko. |
| Urne de Pólya par bloc neurone × type (expert supplémentaire) | −0,6 Ko sur un grand sous-graphe, environ −5 Ko estimés : sous le seuil. |
| Force de la connexion jumelle comme contexte de présence | −13 Ko même en trichant (non décodable). |
| Deviner les fiches de rôle au lieu de les transmettre (lecture entrelacée des lignes) | Estimé à −105 à −170 Ko. Mais lire une ligne dans le désordre coûte environ 16 bits par ligne au codec : **net −2 à −5 Ko**. |
| Types fabriqués automatiquement depuis les fiches (sans étiquette) **en plus** des types annotés | −12 Ko, mais 33 Go de mémoire au décodage. Très utile en revanche sans annotations : −126 Ko sur FlyWire, −278 Ko sur MaleCNS. |
| Ordre des neurones selon la position 3D (courbe de Hilbert) | +662 Ko sur FlyWire, +1,1 Mo sur MaleCNS ; **gagnant sur la souris** (−99 Ko), où le câblage est local. |
| Grammaire de motifs, colonnes à positions apprises, territoires, couches d'amélioration, duplication-divergence, marché d'appariement, classements, coder le complément | Toutes perdantes face au modèle latent. |
| Plus de passes de réoptimisation des fiches de rôle au-delà de 18 | Convergé : −1,3 Ko pour 2 passes de plus. |

### Modélisation des poids
| Idée | Résultat |
|---|---|
| Facteur multiplicatif par bloc neurone × type, ou urne sur les poids | Au plus −14 Ko même en trichant ; 0 à −5 Ko attendus. |
| Compromis « nombre × taille » (plus de partenaires → synapses plus petites ?) | Non (corrélation ≈ ±0,04). |
| Synapses polyadiques, modèle de « restaurant chinois » par neurone | Perdants. |
| Réentraîner le réseau binomiale négative et les coefficients du prédicteur linéaire | ±1 Ko : le codec compense déjà. |
| Fiches de rôle apprises aussi sur les poids | +3,4 Ko (perte). |

### Architecture
| Idée | Résultat |
|---|---|
| Gros réseau de prédiction sur GPU | La taille plafonne vite : le réseau en ligne 64 × 2 suffit. |
| Taille des fiches de rôle (12 ou 24 au lieu de 16) | Sur la souris, 12 fait gagner 17 Ko en idéal et 24 en perd 70. Incompatible avec les tables actuelles sans réécriture. |
| Retirer les experts jumeaux ou réciprocité sur un cerveau qui n'en a pas (souris) | −0,5 Ko : le mélange apprend déjà à les ignorer. |

## 6. Reproduire

```sh
# 1. Données d'entrée (≈ 104 Mo, dépôt public de Shiu et al. 2024, FlyWire v783)
sh scripts/get_data.sh

# 2. Dépendances
pip install numpy numba pandas pyarrow

# 3. Juge : encode, décode dans un dossier isolé, vérifie l'empreinte, compte la taille
python scripts/evaluate.py candidates/rans_v27
#   -> results/rans_v27.json ; attendu : octets_total 11 970 469, sha256_blob 6bd33065…
```

Le décodeur ne lit que le fichier compressé. Les fichiers de `recherche/` (ordre des neurones, jumeaux, fiches de rôle, tables) servent seulement à l'**encodeur**. Tout ce dont le décodeur a besoin est dans le fichier compressé, et donc compté.

Règles du juge (`scripts/evaluate.py`) :
1. aller-retour exact, avec la même empreinte SHA-256 que les données canoniques ;
2. décodage dans un processus et un dossier séparés, sans accès aux données d'origine ;
3. taille comptée = fichier compressé + code du décodeur compressé en xz.

## 7. Structure du dépôt

```
candidates/rans_v27/   codec (encode / decode), Python + numba
recherche/…            ingrédients de l'encodeur (ordre, jumeaux, fiches de rôle, tables)
scripts/               juge, mise en forme canonique, mesures de référence (brotli / xz)
results/               résultats du juge
```

## 8. Données et crédits

- Connectome FlyWire v783 : Dorkenwald et al., *Nature* 2024 ; Schlegel et al., *Nature* 2024. Les données sont téléchargées depuis le dépôt public du modèle de Shiu et al., *Nature* 2024, et ne sont pas redistribuées ici.
- Comparaisons de généralisation : MaleCNS (Janelia FlyEM, 2025), BANC, hemibrain, MICrONS minnie65 v1507.
