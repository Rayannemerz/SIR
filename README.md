# SIR

Pensez à mettre le fichier examen.csv (du répertoire SIR-donnée)  dans le même répertoire avant de run. Mettre la ligne 7  en BASE_DIR = "." au lieu de BASE_DIR = ".." 
Le but est d'être cohérent avec l'organisation de votre répertoire

collect.py : audite les masques, compare cc3d vs SciPy en connexités 18 et 26. (masques complets+ changements)

Génère : comparaison_connexite.csv

generer_labels.py : individualise chaque lésion en 3D et attribue les labels par ordre décroissant de volume.

Génère : cartes_labels/c18/*.nii.gz, cartes_labels/c26/*.nii.gz et traces_etiquetage_lesions.csv (labels attribués, volume calculé)

visualiser_lesions.py : génère les planches comparatives (FLAIR | c18 | c26) avec zoom automatique sur les coupes divergentes.
