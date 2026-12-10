# Divergences connues vs oracle bwa-mem2 2.3

Suivi de la traine de parite. Chaque entree : champ concerne, cause, statut, plan.

## Acceptees (par conception)

- **Reads apparies : refus du meme fichier et des numeros de mate incompatibles. ACCEPTE (#152/#153).**
  Avec deux fichiers, MEM4 refuse deux chemins vers le meme fichier ordinaire ou le meme FIFO
  Unix, y compris via l'entree standard sur Unix. Avec deux fichiers ou en mode `-p`, il refuse
  un suffixe `/1` ou `/2` ou un champ CASAVA complet qui contredit la position du read. Ces refus
  evitent de produire des paires incorrectes. Les reads sans indication restent acceptes.
  Mesure avec l'archive Linux officielle bwa-mem2 v2.3 (banniere `2.2.1`), `testdata/tiny` et
  une paire synthetique par cas. Pour le meme fichier passe deux fois, les suffixes inverses et
  les champs CASAVA inverses (`2:N:0:ACGT` puis `1:N:0:ACGT`), MEM2 sort en 0 et emet deux
  records SAM apparies. Les deux inversions ont ete mesurees avec deux fichiers et avec `-p`.
  MEM4 sort en 1 sans record dans les cinq cas. Les controles bien etiquetes et sans etiquette
  sortent en 0 et emettent les deux mates dans les deux outils et les deux modes.

- **Mode `--meth` : l'oracle est bwa-mem3 0.18, pas bwa-mem2.** bwa-mem2 n'a pas de mode
  methylation. Parite octet a octet avec bwa-mem3 0.18 via `scripts/meth_oracle_diff.sh` ; les
  ecarts restants (hors jeu de test) sont listes dans `docs/meth-mode.md`.

- **`--tie-break name` et `--md short|none` : options de bwa-mem3, hors bwa-mem2. ACCEPTE, opt-in.**
  `--tie-break name` (bwa-mem3 0.18) tire les egalites de score du nom du read au lieu de sa position
  dans l'entree ; `--md none` (bwa-mem3 0.17) n'ecrit pas MD:Z, `--md short` n'y liste que ce que NM
  compte (identique a `full` hors `--meth`). Sans ces options, la sortie ne change pas. Avec elles,
  parite octet a octet avec bwa-mem3 0.18 `--compat=bwa-mem2 --compat-allow-divergent` (GIAB, SE et
  PE) et avec son `--meth` (`scripts/meth_oracle_diff.sh`).

- **`--alt-project keep-alt|primary` et `--alt-project-exclude-bed` : options de bwa-mem3 0.18 (#775,
  #802), hors bwa-mem2. ACCEPTE, opt-in.** Les hits sur un contig ALT sont projetes sur l'assemblage
  primaire via `<idxbase>.alt` avant le marquage primaire, pestat, le rescue et l'appariement (tag
  `XL:Z`) ; `primary` retire les hits ALT non projetes, les `@SQ` ALT, et ecrit `OA:Z` sur un read
  rendu non aligne. Sans l'option, la sortie ne change pas. Avec elle, parite octet a octet avec
  bwa-mem3 0.18 sur ses propres fixtures ALT (`scripts/alt_project_diff.sh` : 85 executions, off,
  keep-alt, primary, SE et PE, avec et sans BED), en retirant `@PG`, `@HD` et les tags `HN:i`/`MQ:i`
  que le fork ecrit par defaut. Non portes : `--alt-project-min-gap` (experimental, 0 par defaut
  dans le fork), `BWAMEM3_ALT_PROJECT_PAIR_GAP` et `BWAMEM3_ALT_PROJECT_TRACE` (developpeur), la
  sortie `--bam` du fork (filtre de la table des contigs), le `.hdr`/`.dict` d'index (non lu par
  bwa-mem4). Les messages d'erreur reprennent le texte du fork, prefixe `Error:`.

- **Scoring non defaut (`-A 2`) : bwa-mem2 ne s'accorde pas avec lui-meme, et nous suivons son build
  arm64. FIGE (2026-08-18).** Sous un score de match non defaut, les builds x86_64 et arm64 de
  bwa-mem2 2.3 produisent des alignements differents sur les memes reads. Ce n'est pas une
  divergence de notre part : c'est l'oracle qui se contredit selon la machine qui l'execute.

  Nous suivons le build **arm64**, parce que c'est lui qui respecte la loi d'echelle imposee par
  l'algorithme : multiplier toute la matrice de score par k doit multiplier les scores par k sans
  changer les alignements retenus, et le build x86_64 ne le fait pas. Notre parite sous `-A 2` est
  donc enoncee contre le build arm64, explicitement, et un lecteur qui compare nos sorties a un
  bwa-mem2 x86_64 sous `-A 2` verra des differences qui ne sont pas les notres.

  Remonte en amont comme [bwa-mem2#297](https://github.com/bwa-mem2/bwa-mem2/issues/297), ouvert
  depuis ce projet. **Sans reponse ni commentaire au 2026-08-18**, un mois apres son ouverture, d'ou
  le figeage de cette formulation plutot qu'une attente indefinie : si upstream tranche un jour dans
  l'autre sens, c'est cette entree qu'il faudra rouvrir, et l'oracle de reference avec elle.

- **`-p` sur une entree ou deux reads consecutifs ne sont pas des mates : nous refusons, bwa
  bascule en single-end. ACCEPTE, avec erreur explicite.** `bseq_classify` (bwa) partitionne un
  lot : les reads dont les noms consecutifs concordent deviennent des paires, les autres passent
  par le chemin single-end, dans la meme execution. Notre lecteur `-p` s'arrete plutot, avec un
  message qui nomme les deux reads et dit ce que bwa aurait fait.

  Mesure : sur un fichier de 4 reads aux noms tous distincts, l'oracle emet 4 enregistrements
  single-end (FLAG 0) et nous n'en emettons aucun. Idem sur un nombre impair de reads.

  Le choix est deliberat : `-p` designe un FASTQ entrelace, ou les mates PARTAGENT leur nom (les
  suffixes `/1` et `/2` sont deja retires avant la comparaison). Un fichier ou ils ne le partagent
  pas n'est pas entrelace, et l'apparier silencieusement produirait des paires fausses avec des
  TLEN et des MAPQ faux, ce qu'aucun lecteur en aval ne peut detecter. Porter `bseq_classify`
  reste possible ; ce n'est pas fait, et c'est ecrit ici plutot que decouvert.

- **Reads commencant a quelques bases du DEBUT d'un contig : bwa-mem2 les place a POS 1 avec un `NM`
  absurde, nous suivons bwa 0.7.19. ACCEPTE (4.4.x).** Sur une reference de 80 kb decoupee dans
  `testdata/tiny`, et des reads de 150 bases pris aux offsets 1 a 11, bwa-mem2 2.3 place **les 11**
  a POS 1. L'enregistrement se contredit lui-meme : `150M`, `AS:i:150` (le score d'un appariement
  parfait) et `NM:i:110`. bwa 0.7.19 et nous placons les 11 correctement, avec `NM:i:0`.

  Le declencheur est la reference, pas la taille seule : en balayant les longueurs de 20 kb a 200 kb
  par tranches de 20 kb, le nombre de reads mal places par l'oracle fait 3, 8, 0, 11, 8, 3, 0, 11, 1,
  3. Cette irregularite est la signature d'une lecture hors borne, pas d'un seuil. La sortie de
  l'oracle est **deterministe** (trois executions identiques), donc ce n'est pas une donnee non
  initialisee au sens le plus simple.

  Le fixture livre (`testdata/tiny/tiny.fa`, 200 001 bases) ne le declenche pas, ce qui est la seule
  raison pour laquelle nos 76 cas de parite et nos 150 000 paires wgsim restent octet-identiques :
  wgsim tire bien ~11 reads sur 150 000 dans les 15 premieres bases, et sur CE fixture l'oracle les
  place correctement.

  Nous ne reproduisons pas. C'est la meme exception que les deux entrees ci-dessous : reproduire une
  sortie qui se contredit elle-meme n'est pas reproduire une sortie, et l'implementation de
  reference que bwa-mem2 dit reprendre, bwa 0.7.19, est d'accord avec nous. Le cas est garde dans
  `scripts/upstream_repros.sh`.

- **Une base `-` dans un read : bwa-mem2 tronque sa propre sortie, nous emettons `N`. ACCEPTE
  (4.4.x).** `nst_nt4_table` de bwa donne le code **5** au caractere `-` (et 4 a tout le reste), or
  SEQ est imprime par `"ACGTN"[code]` : l'index 5 lit le terminateur de la chaine, un octet NUL
  part dans le `kstring`, et `fputs` s'arrete dessus. Le resultat n'est pas un enregistrement
  different : c'est un SAM **coupe au milieu de la colonne 10**, qui perd aussi tous les
  enregistrements suivants du meme tampon. Mesure ici sur un read de 150 bases avec un seul `-` en
  position 10 : la sortie de l'oracle s'arrete apres 10 bases de SEQ.

  Notre table donne 4 (`N`) a `-` comme a n'importe quel autre octet, donc nous emettons un
  enregistrement complet et valide. C'est la meme exception que les crashs de
  `scripts/upstream_repros.sh` : reproduire une sortie tronquee n'est pas reproduire une sortie.

  Tous les AUTRES octets hors `ACGTacgt` (`N`, lettres IUPAC, `.`, `*`, espace) donnent `N` des
  deux cotes, verifie un par un contre l'oracle. C'est notre chemin single-end qui s'en ecartait
  jusqu'en 4.4.x, en recopiant les octets bruts du FASTQ dans SEQ ; corrige, avec le passage en
  majuscules que cela impliquait aussi.

- **`@PG` : DECIDE (4.0.0). Nous emettons notre propre identite, definitivement.** Notre sortie
  emet `ID:bwa-mem4 PN:bwa-mem4 VN:<ver> CL:<notre argv>`, l'oracle emet `bwa-mem2`. Exclu du gate
  d'octet-identite (on compare `@SQ` + les lignes d'alignement).

  L'option alternative etait de se faire passer pour `bwa-mem2` dans le `@PG`, ce qui aurait rendu
  la sortie octet-identique **y compris l'en-tete**. Rejete : le `@PG` est le seul endroit d'un BAM
  qui enregistre quel binaire a produit les donnees, et c'est precisement ce que lisent les audits
  de provenance et les pipelines de reproductibilite. Usurper ce champ rendrait tout BAM produit
  ici intracable, pour gagner une ligne d'en-tete que le gate exclut de toute facon. Un aligneur
  qui ment sur sa propre identite est un probleme, pas une fonctionnalite.

  Consequence assumee : `diff` brut entre une sortie bwa-mem2 et une sortie bwa-mem4 montrera
  toujours cette ligne. Tous les scripts du depot filtrent `^@PG` pour cette raison.

- **FASTQ tronque : nous echouons la ou bwa-mem2 ecrit une sortie partielle. ACCEPTE (2026-11-03).**
  Sur un FASTQ texte coupe en plein record, bwa-mem2 ecrit les records lisibles et sort avec le code 0.
  Sur un gzip tronque, il les ecrit aussi, puis sort avec le code 1. Nous sortons avec le code 1 et le
  message nomme la cause ; le lot en cours n'est pas ecrit. Un fichier incomplet qui passe pour un
  resultat complet est le pire cas pour un pipeline, donc nous ne suivons pas l'oracle ici.

- **Valeurs negatives : refusees sauf pour `-t` et `-K`. ACCEPTE (2026-11-03).** bwa-mem2 lit ses
  options avec `atoi` et accepte tout. `-t` et `-K` ont un sens defini (ramenes au defaut) et donnent
  ses records. Les autres options numeriques restent une erreur en ligne de commande : les laisser
  passer ferait paniquer `-w` et `-B` (appaire), et changerait les records sous `-k`, `-Q` et `-B`,
  pour des valeurs qui n'ont pas de sens. Mesure sur 200 paires simulees et `testdata/tiny`.

- **`index` sur un prefixe deja indexe : nous refusons, bwa-mem2 reecrit. ACCEPTE (2026-12-07, #149).**
  bwa-mem2 reecrit les cinq fichiers en place, ce qui casse un `mem` qui les lit au meme moment.
  Nous refusons tout composant existant sous `<prefix>` et `<prefix>.meth` (`--force` est accepte
  et ne remplace rien), creons chaque fichier avec `create_new`, et posons `<prefix>.b4lock` et
  `<prefix>.meth.b4lock` pendant le build. Une fin normale ou une erreur les retire ; un arret force
  (Ctrl-C, OOM, timeout de l'ordonnanceur) les laisse, avec les fichiers partiels, et le build
  suivant refuse tant qu'ils ne sont pas supprimes a la main. Exception : `index --mmi` sur un index
  ordinaire complet et sans marqueur ne touche pas aux cinq fichiers et ne construit que le `.mmi`.
  Mesure (bwa-mem2 2.2.1, `testdata/tiny`) : un second `index` sort en 0 et reecrit `.pac`.

- **`-o` egal a un fichier de reads : nous refusons, bwa-mem2 l'ecrase. ACCEPTE (2026-12-07, #141).**
  bwa-mem2 ouvre `-o` avec `fopen("w")` et detruit l'entree avant de la lire. Nous comparons
  peripherique et inode (liens durs et symboliques compris ; identifiant de fichier sous Windows),
  apres avoir retire les formes HTSlib `##idx##` et `file://`. Mesure (bwa-mem2 2.2.1) :
  `mem -o reads.fq tiny.fa reads.fq` sort en 0 et `reads.fq` ne contient plus que du SAM.

- **`-o` ouvert apres le chargement de l'index : une sortie existante survit a un index invalide.
  ACCEPTE (2026-12-07, #151).** bwa-mem2 ouvre `-o` en lisant ses options, donc la tronque avant de
  verifier l'index. Nous chargeons et validons l'index et `.alt` d'abord, et refusons `-o` quand il
  designe un fichier de l'index, un `.alt` absent, ou `preload:`. Contrepartie : un `-o` non
  inscriptible (repertoire absent) n'echoue qu'apres le chargement complet de l'index. Mesure
  (bwa-mem2 2.2.1) : `mem -o out.sam idx_absent reads.fq` sort en 1 et `out.sam` est vide.

## Résolu (phase 8, via oracle instrumenté)

- **Parité des régions sous-optimales (`XS`) + MAPQ, SE et PE : RÉSOLU.** Sur 5000 reads/paires
  wgsim (chr20 2 Mb) : **SE 5000/5000** (100%), **PE 9999/10000**. Deux causes racines, trouvées en
  comparant à un **oracle bit-identique instrumenté** (rebuild sse2neon v1.8.0 + safestringlib
  v1.2.0 + les 2 patches, recette Homebrew reproduite dans `scratchpad/oracle-build` ; sortie
  byte-identique au binaire installé hors `@PG`) qui dumpe SMEMs, chaînes pré/post-`mem_chain_flt`,
  régions post-`mark_primary` et les entrées de `mem_approx_mapq_se` :

  1. **Ordre des chaînes + tri instable dans `mem_chain_flt`** (résout 340 SE + 622 PE, tous des
     régions sous-optimales à un locus différent). bwa-mem2 stocke les chaînes dans un kbtree keyé
     par `pos` et les parcourt **in-order** (donc `pos` croissant) avant un `ks_introsort` **instable**
     (comparateur `flt_lt = a.w > b.w`). Pour deux chaînes de **poids égal** qui se chevauchent sur
     la query, le gagnant dépend (a) de l'ordre d'entrée et (b) de la permutation exacte de
     l'introsort. On construisait les chaînes en ordre d'occurrence + tri **stable** → on gardait
     l'autre locus. Fix : `build_chains` trie les chaînes par `pos`, et `mem_chain_flt` utilise un
     portage fidèle de `ks_introsort` (quicksort médiane-de-3 + fallback combsort + insertsort final)
     dans `crates/bwa-chain/src/lib.rs`. Le primaire (poids max) est toujours choisi identiquement.

  2. **`mapQ_coef_fac` est un `int` dans bwa-mem2** (résout 23 SE + 6 PE, MAPQ seule, régions
     identiques). `o->mapQ_coef_fac = (int)log(50) = 3`, pas `3.912`. On stockait le flottant
     `ln(50)` → MAPQ trop élevée sur les cas limites (ex. `_96f` : oracle 8, nous 15). Fix :
     `MemOpt::mapq_coef_fac = (50.0_f64.ln() as i32) as f64` dans `crates/bwa-core/src/opt.rs`.

  Vérifié sans régression, `-t8` == `-t1` byte-identique (hors `@PG`).

## En cours (résidu)

- **`-a` + contigs ALT : RESOLU.** Le residu de 23 enregistrements secondaires manquants sur
  200 026 est corrige. Cause racine : `mem_reg2sam` jetait **tous** les secondaires sans condition
  (`if p.secondary >= 0 { continue }`), alors que le C ne les jette que si `p->is_alt ||
  !(opt->flag&MEM_F_ALL)` (`bwamem.cpp:1541`). Le commentaire en place annoncait lui-meme que le
  support de `-a` restait a faire sur ce chemin.

  Ce n'etait donc **pas** un bug ALT : c'etait `-a` non supporte dans le chemin `no_pairing` du
  paired-end. Les contigs ALT n'ont fait que produire des reads qui empruntent ce chemin (mate non
  mappe) avec des regions secondaires, ce qu'aucun jeu de test precedent ne faisait.

  Le test de la drop-ratio a aussi recu la borne `p->secondary < INT_MAX` du C, qui n'est pas
  cosmetique : la branche ALT de `mem_mark_primary_se` gare les hits ALT a `secondary = INT_MAX`,
  et indexer `a[INT_MAX]` est un panic, pas un octet faux.

  Verifie : reproduction reduite a 4 paires (31 enregistrements de chaque cote), puis GRCh38 complet
  100 000 paires, **les trois cas byte-identiques** : defauts 200 003, `-j` 200 000, `-a` 200 026.

- **1 enregistrement PE (`XS` cosmétique).** `_f3e` mate-2 : oracle `XS:i:33`, nous `44` ; MAPQ=60,
  FLAG/POS/CIGAR/AS/MC identiques. La chaîne sous-optimale est au **même locus** (`rb=3189858`)
  mais avec une **composition de seeds différente** (`seedcov` oracle 50 vs nous 20) sur un locus
  répétitif, d'où une extension SW banded qui termine à un score différent. Cause **distincte** des
  deux ci-dessus (extension, pas chaînage/MAPQ). `XS` purement cosmétique ; non poursuivi pour ne
  pas risquer la parité SE 100 % / extension du primaire.

- **`XA:Z` (hits alternatifs, `mem_gen_alt`) : PORTÉ (phase 8, byte-identique).** `xa_group` +
  `mem_gen_alt` (`crates/bwa-mem/src/alt.rs`), champ `secondary_all` sur `MemAlnReg` (swap
  primaire/secondaire PE), tag émis après `SA` dans `mem_aln2sam`. Résout les 37 enregistrements
  `XA_tag` PE (et l'équivalent SE) sans régression. Les rares `XA` encore divergents sont **à
  l'intérieur** d'enregistrements déjà touchés par la cascade sous-optimale (jeu de régions
  différent), pas un bug de `mem_gen_alt`.

- **Mate rescue (`mem_matesw` / `ksw_align2`) : PORTÉ (phase 8, byte-identique).** `ksw_align2`
  scalaire (SW local avec coords début/fin via passe inverse + 2ᵉ meilleur score) dans
  `bwa-extend`, `mem_matesw` + `bns_fetch_seq` dans `pe.rs`, branché dans `mem_sam_pe` avant le
  marquage primaire. Sur paires concordantes toutes les orientations sont « skip » → no-op (pas de
  régression). Résout la paire `_822229` (mate `5S145M` réaligné + `MC`) : PE 9366 → **9369/10000**.
