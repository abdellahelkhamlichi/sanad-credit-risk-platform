# SANAD : plateforme de risque de crédit sur 795 262 prêts réels

**[Ouvrir la page interactive](https://abdellahelkhamlichi.github.io/sanad-credit-risk-platform/)**

SANAD estime la probabilité de défaut de prêts aux petites entreprises, en déduit les provisions IFRS 9 selon quatre scénarios
économiques, puis vérifie chaque mois que le modèle tient encore. Les données sont publiques (Small Business Administration, États-Unis).

**Le constat de départ.** La durée du prêt semble être la meilleure variable du fichier, et des modèles publiés l'utilisent. Or cette colonne semble modifiée
après le défaut : avec elle, l'AUC atteint 0,96 ; sans elle, 0,73. SANAD garde le chiffre honnête.

**Ce que le projet contient**

- variables reconstruites telles qu'elles étaient connues à chaque date, avec un test qui réécrit le futur et vérifie que rien ne bouge ;
- scorecard et LightGBM comparés sur onze années hors échantillon, avec une règle de choix fixée à l'avance ;
- PD à vie avec remboursement anticipé comme risque concurrent, sévérité, trois stades et garantie SBA ;
- suivi mensuel, registre de modèles, API et page de démonstration.

**Ce qui ne marche pas, et qui est écrit**

- Le niveau des défauts se prévoit mal d'une année à l'autre. Sur la dernière année, le modèle sous-estime les petits prêts.
- Depuis 2012, le chômage n'aide pas à prévoir les défauts. Il sert seulement d'hypothèse de stress.

Résultats complets, lancement et code : [README.md](README.md) et [rapport de validation](docs/validation_report.md).
Démonstration technique, sans prétention de conformité réglementaire.
