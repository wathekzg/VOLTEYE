# Modèle FlexSim 2019 de l'usine VoltEye

**Objectif :** une ligne de production en 3D qui tourne devant le jury et qui **produit les données** analysées par
VoltEye. FlexSim simule l'usine (l'état de chaque machine seconde par seconde) ; VoltEye joue le capteur
unique et l'IA : il calcule le signal électrique total, retrouve la consommation de chaque machine et chiffre
l'énergie gaspillée pendant les attentes.

```
FlexSim : Source → Stock brut → FOUR → Stock 1 → CNC → CONVOYEUR → SOUDAGE → Expédition
               │ toutes les secondes : état de chaque machine (marche / attente / panne / réglage)
               ▼
data/flexsim_etats.csv  ──►  python -m volteye.flexsim_bridge  ──►  page « Usine FlexSim » du tableau de bord
```

Durée de construction : environ 1 h 30. Le modèle tient dans la limite de la version Express (moins de 30 objets).

---

## 1. Paramètres du modèle

Unités du modèle : **secondes** et **mètres** (réglage par défaut de FlexSim 2019, à vérifier dans
*File > Model Settings*).

| Objet (nom exact) | Type FlexSim | Paramètres | Machine VoltEye |
|---|---|---|---|
| `Arrivees` | Source | Inter-Arrivaltime : `exponential(0, 75, 0)` (une pièce toutes les 75 s en moyenne, de façon irrégulière) | — |
| `StockBrut` | Queue | Maximum Content : 50 | — |
| `Four` | Processor | Process Time : `60` | Four / étuve (30 kW) |
| `Stock1` | Queue | Maximum Content : 20 | — |
| `CNC` | Processor | Process Time : `triangular(45, 90, 60, 0)` · panne : MTBF `exponential(0, 3600, 0)`, MTTR `exponential(0, 300, 0)` | Machine CNC (15 kW) |
| `Convoyeur` | Conveyor (straight), 10 m | Speed : 0,5 m/s, soit environ 20 s de trajet | Convoyeur (7 kW) |
| `Soudage` | Processor | Process Time : `triangular(40, 70, 55, 0)` | Poste de soudage (12 kW) |
| `Expedition` | Sink | — | — |

> **Les noms comptent** : le script d'enregistrement recherche les objets `Four`, `CNC`, `Soudage` et
> `Convoyeur`. Respectez exactement l'orthographe, sans accent.

**Pourquoi ces valeurs :** les pièces arrivent en moyenne toutes les 75 s alors que les machines travaillent 55
à 60 s. Elles passent donc environ 20 % du temps **en attente**, sous tension. C'est le gaspillage invisible
que VoltEye doit révéler. Les pannes de la CNC alimentent le volet maintenance.

---

## 2. Construction pas à pas

1. **Nouveau modèle** : *File > New Model*, unités : seconds / meters.
2. **Placer les objets** depuis la *Library* (panneau de gauche), de gauche à droite, à environ 4 m d'écart :
   Source, Queue, Processor, Queue, Processor, Conveyor (*Conveyor > Straight Conveyor*), Processor, Sink.
3. **Renommer** chaque objet (double-clic, champ du nom en haut de la fenêtre Properties) avec les noms du tableau.
4. **Connecter le flux** : maintenez la touche **A** et glissez de chaque objet vers le suivant :
   `Arrivees → StockBrut → Four → Stock1 → CNC → Convoyeur → Soudage → Expedition`.
   Pour le convoyeur, déposez l'extrémité de la connexion sur son début, puis de sa fin vers `Soudage`.
5. **Temps de traitement** : double-clic sur chaque Processor, onglet *Processor*, champ *Process Time*, et
   saisir les valeurs du tableau. Faites de même pour l'*Inter-Arrivaltime* de la Source.
6. **Pannes de la CNC** : *Toolbox* (panneau de droite) > **+** > *Modeling Logic* > **MTBF MTTR**.
   Membres : `CNC` ; MTBF : `exponential(0, 3600, 0)` ; MTTR : `exponential(0, 300, 0)` ; état en panne : *breakdown*.
7. **Vitesse du convoyeur** : double-clic sur le convoyeur, *Speed* = 0.5.
8. **Durée de simulation** : en haut, *Run Time* > *Stop Time* = **28800** (un poste de 8 h).

> Le **compresseur**, l'**éclairage** et la **climatisation** ne font pas partie du flux de pièces : VoltEye les
> ajoute au signal à partir de profils réalistes. Vous pouvez placer des objets décoratifs (Visual Tool ou
> BasicFR) pour qu'ils apparaissent dans la scène 3D.

---

## 3. Enregistrer l'état des machines (indispensable)

### 3.1 Table globale

*Toolbox* > **+** > *Global Table*. Nom : **`EtatsMachines`**, **0 ligne**, **5 colonnes**. Nommez les colonnes
(double-clic sur l'en-tête) : `Temps`, `Four`, `CNC`, `Soudage`, `Convoyeur`.

### 3.2 Événement d'enregistrement (toutes les secondes)

*Toolbox* > **+** > *Modeling Logic* > **User Event**. Nom : `EnregistrerEtats` ; *First Event Time* : `0` ;
*Repeat Event Time* : `1`. Dans *Event Code*, collez :

```c
/**Enregistre chaque seconde l'état des 4 machines pour VoltEye.
 Codes : 1 = marche, 2 = attente, 3 = panne, 4 = réglage, 0 = autre*/
treenode t = reftable("EtatsMachines");
if (time() < 0.5) settablesize(t, 0, 5);
addtablerow(t);
int r = gettablerows(t);
settablenum(t, r, 1, time());
for (int i = 1; i <= 4; i++) {
	string nom = "Four";
	if (i == 2) nom = "CNC";
	if (i == 3) nom = "Soudage";
	if (i == 4) nom = "Convoyeur";
	treenode o = model().find(nom);
	int code = 0;
	if (objectexists(o)) {
		int s = getstatenum(o);
		if (s == STATE_PROCESSING || s == STATE_CONVEYING || s == STATE_BUSY) code = 1;
		else if (s == STATE_IDLE || s == STATE_EMPTY || s == STATE_BLOCKED
		         || s == STATE_WAITING_FOR_OPERATOR || s == STATE_WAITING_FOR_TRANSPORTER) code = 2;
		else if (s == STATE_BREAKDOWN || s == STATE_DOWN || s == STATE_SCHEDULED_DOWN) code = 3;
		else if (s == STATE_SETUP) code = 4;
	}
	settablenum(t, r, i + 1, code);
}
```

### 3.3 Export automatique en fin de poste

Deuxième **User Event** : nom `ExporterCSV` ; *First Event Time* : `28799` ; pas de répétition. *Event Code* :

```c
/**Exporte la table vers VoltEye puis arrête la simulation*/
exporttable(reftable("EtatsMachines"), "C:/Users/wathe/Desktop/challenge/volteye/data/flexsim_etats.csv", 1);
stop();
```

> Créez le dossier `volteye\data` s'il n'existe pas encore. Si `exporttable` est refusé par votre version :
> ouvrez la table `EtatsMachines`, sélectionnez tout (Ctrl+A), copiez et collez dans Excel, puis enregistrez
> au format **CSV** sous `volteye\data\flexsim_etats.csv`.

---

## 4. Lancer et vérifier

1. **Reset** puis **Run**. Accélérez avec le curseur *Run Speed* pour un poste complet en quelques secondes.
2. Vérifiez que `data/flexsim_etats.csv` contient environ 28 800 lignes et des codes 1, 2 et 3.
3. Facultatif mais efficace devant le jury : *Dashboards* > *Add a Dashboard* > **State Pie** sur les 4 machines.
   Les camemberts FlexSim montreront la part d'attente, que VoltEye convertit ensuite en kWh, TND et CO₂.

---

## 5. Analyse par VoltEye

Depuis le dossier `volteye`, avec l'environnement activé :

```bash
python -m volteye.flexsim_bridge data/flexsim_etats.csv
```

puis ouvrez le tableau de bord (`streamlit run app/streamlit_app.py`), page **« Usine FlexSim »**. Vous pouvez
aussi y déposer directement un nouveau CSV exporté de FlexSim.

**Puissance de chaque état** (hypothèses de `volteye/flexsim_bridge.py`, modifiables) :

| Machine | Marche | Attente (sous tension) | Panne | Réglage |
|---|---|---|---|---|
| Four | 90 % | 45 % (maintien en température) | 0 % | 30 % |
| CNC | 80 % | 22 % (broche et commande sous tension) | 0 % | 30 % |
| Soudage | 75 % | 8 % (veille du générateur) | 0 % | 30 % |
| Convoyeur | 80 % | 50 % (tourne à vide) | 0 % | 30 % |

---

## 6. Scénario de démo devant le jury (45 s)

1. **FlexSim (15 s)** : la ligne tourne en 3D. « Voici une usine : quatre machines, des pièces, des pannes
   aléatoires. Rien n'a l'air cassé. »
2. **VoltEye, page Usine FlexSim (20 s)** : « Le capteur ne voit que ce signal total. VoltEye retrouve chaque
   machine… et révèle que le four reste chaud pendant les attentes : tant de kWh, de dinars et de CO₂ par poste. »
3. **Recommandation (10 s)** : « Avec un arrêt automatique après 2 minutes d'attente, l'usine économise X %. »

---

## 7. Dépannage

| Problème | Solution |
|---|---|
| Une constante `STATE_...` est inconnue | Supprimez-la de la condition (elle n'existe pas dans votre version) et relancez. |
| Le CSV contient seulement des 0 | Les objets ne sont pas nommés exactement `Four`, `CNC`, `Soudage`, `Convoyeur`. |
| La CNC n'est jamais en panne (pas de code 3) | Vérifiez que la CNC est membre du MTBF MTTR et que la simulation dure 8 h. |
| `exporttable` échoue | Utilisez le copier-coller vers Excel (section 3.3). |
| Le modèle dépasse la limite d'objets (version Express) | Supprimez les objets décoratifs ; le flux complet utilise moins de 10 objets. |
