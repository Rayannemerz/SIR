# SIR
Lecture du catalogue (examens.csv) : le script a lu le tableau de tous les examens et a filtré uniquement ceux dont type_masque == "complet" (les examens où toutes les lésions du patient ont été dessinées par les experts), ce qui a donné 198 examens.   

Localisation des fichiers : pour chacun des 198 examens, il est allé chercher le fichier _lesion.nii.gz correspondant dans les sous-dossiers de grille_acquisition.Test de vitesse et de justesse (Partie 1) : il a pris les 5 examens ayant le plus gros volume total de lésions (jusqu'à 71,7 mL), les a chargés en mémoire 3D avec nibabel, puis a compté les lésions avec SciPy et avec cc3d en chronométrant les deux. 

Résultat : égalité parfaite sur les comptes, victoire écrasante de cc3d sur la vitesse.Comptage massif en 6, 18 et 26 (Partie 2) : il a ouvert les 198 masques 3D un par un et a demandé à cc3d de compter les lésions trois fois (avec 6, 18 et 26 voisins).

Création de la preuve (comparaison_connexite.csv) : il a enregistré un tableau contenant, pour chaque examen, son nom, son jeu de données, son type d'acquisition (2D ou 3D), le nombre de lésions en 6, 18 et 26, et l'écart entre 6 et 26.Calcul du résumé final : il a regroupé ce tableau par jeu de données (MSLesSeg, MSSEG1, OpenMS_transversal) et calculé la médiane de chaque colonne. On voit que plus on passe de 6 à 26, moins il y a de lésions (car certaines taches fusionnent), avec un écart médian de 2 à 7 lésions selon le jeu.
