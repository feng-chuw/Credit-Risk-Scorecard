window.SCORECARD = {
  "metrics": {
    "train_rows": 120018,
    "holdout_rows": 29982,
    "holdout": {
      "roc_auc": 0.8610452609586954,
      "gini": 0.7220905219173908,
      "ks": 0.5690842309821581,
      "average_precision": 0.3799603303627857,
      "brier_score": 0.04835846974366176,
      "log_loss": 0.1769672825368793,
      "event_rate": 0.06453872323394036,
      "mean_pd": 0.06563511647836445
    },
    "constant_risk_holdout": {
      "roc_auc": 0.5,
      "gini": 0.0,
      "ks": 0.0,
      "average_precision": 0.06453872323394036,
      "brier_score": 0.06038174875969349,
      "log_loss": 0.23934418589963397,
      "event_rate": 0.06453872323394036,
      "mean_pd": 0.06741488776683499
    },
    "cv_auc_mean": 0.8557297552366293,
    "cv_auc_std": 0.005449252312766102,
    "score_psi": 0.00036702921629846487
  },
  "bands": [
    {
      "band": 1,
      "accounts": 3000,
      "events": 1057,
      "mean_pd": 0.338410194044,
      "event_rate": 0.352333333333,
      "lift": 5.45925478036,
      "cumulative_capture": 0.546253229974
    },
    {
      "band": 2,
      "accounts": 2997,
      "events": 342,
      "mean_pd": 0.101970480548,
      "event_rate": 0.114114114114,
      "lift": 1.76814954489,
      "cumulative_capture": 0.722997416021
    },
    {
      "band": 3,
      "accounts": 2998,
      "events": 202,
      "mean_pd": 0.0633933371572,
      "event_rate": 0.0673782521681,
      "lift": 1.04399729018,
      "cumulative_capture": 0.827390180879
    },
    {
      "band": 4,
      "accounts": 3004,
      "events": 121,
      "mean_pd": 0.043078619688,
      "event_rate": 0.0402796271638,
      "lift": 0.624115649418,
      "cumulative_capture": 0.88992248062
    },
    {
      "band": 5,
      "accounts": 2993,
      "events": 78,
      "mean_pd": 0.0307281634374,
      "event_rate": 0.0260608085533,
      "lift": 0.403801117336,
      "cumulative_capture": 0.93023255814
    },
    {
      "band": 6,
      "accounts": 3002,
      "events": 48,
      "mean_pd": 0.0231100802333,
      "event_rate": 0.0159893404397,
      "lift": 0.247748012953,
      "cumulative_capture": 0.95503875969
    },
    {
      "band": 7,
      "accounts": 2995,
      "events": 24,
      "mean_pd": 0.0186234608651,
      "event_rate": 0.00801335559265,
      "lift": 0.124163528361,
      "cumulative_capture": 0.967441860465
    },
    {
      "band": 8,
      "accounts": 2997,
      "events": 21,
      "mean_pd": 0.0150744459472,
      "event_rate": 0.00700700700701,
      "lift": 0.10857058609,
      "cumulative_capture": 0.978294573643
    },
    {
      "band": 9,
      "accounts": 3005,
      "events": 15,
      "mean_pd": 0.0121840946912,
      "event_rate": 0.00499168053245,
      "lift": 0.0773439616144,
      "cumulative_capture": 0.986046511628
    },
    {
      "band": 10,
      "accounts": 2991,
      "events": 27,
      "mean_pd": 0.00958211742134,
      "event_rate": 0.00902708124373,
      "lift": 0.139870775116,
      "cumulative_capture": 1.0
    }
  ],
  "folds": [
    {
      "fold": 1,
      "accounts": 24004,
      "features": 10,
      "roc_auc": 0.859315837727,
      "gini": 0.718631675455,
      "ks": 0.556130552811,
      "average_precision": 0.385395421315,
      "brier_score": 0.0524514900941,
      "log_loss": 0.189276893834,
      "event_rate": 0.0703632727879,
      "mean_pd": 0.0669241400393
    },
    {
      "fold": 2,
      "accounts": 24004,
      "features": 10,
      "roc_auc": 0.856282938113,
      "gini": 0.712565876227,
      "ks": 0.561932616232,
      "average_precision": 0.367269583114,
      "brier_score": 0.0500816173187,
      "log_loss": 0.182154568607,
      "event_rate": 0.0658640226629,
      "mean_pd": 0.0684203857237
    },
    {
      "fold": 3,
      "accounts": 24004,
      "features": 10,
      "roc_auc": 0.84623222746,
      "gini": 0.69246445492,
      "ks": 0.532836924853,
      "average_precision": 0.358927286455,
      "brier_score": 0.0527086236962,
      "log_loss": 0.192089553045,
      "event_rate": 0.0688218630228,
      "mean_pd": 0.0670391165886
    },
    {
      "fold": 4,
      "accounts": 24003,
      "features": 10,
      "roc_auc": 0.859134449069,
      "gini": 0.718268898139,
      "ks": 0.561855806142,
      "average_precision": 0.369376676695,
      "brier_score": 0.0506509796711,
      "log_loss": 0.183472006557,
      "event_rate": 0.0666583343749,
      "mean_pd": 0.066842209877
    },
    {
      "fold": 5,
      "accounts": 24003,
      "features": 10,
      "roc_auc": 0.857683323813,
      "gini": 0.715366647626,
      "ks": 0.566475257526,
      "average_precision": 0.375391278899,
      "brier_score": 0.0492606777411,
      "log_loss": 0.18005187551,
      "event_rate": 0.0653668291464,
      "mean_pd": 0.0678035567126
    }
  ],
  "psi": [
    {
      "bin": "(-inf, 564.6056008378181]",
      "reference_count": 12002,
      "reference_share": 0.100001666417,
      "current_count": 2910,
      "current_share": 0.097058234941,
      "psi": 8.79370505465e-05
    },
    {
      "bin": "(564.6056008378181, 584.5214970494384]",
      "reference_count": 12002,
      "reference_share": 0.100001666417,
      "current_count": 3015,
      "current_share": 0.100560336202,
      "psi": 3.1123815265e-06
    },
    {
      "bin": "(584.5214970494384, 597.5241578099603]",
      "reference_count": 12004,
      "reference_share": 0.100018330584,
      "current_count": 3043,
      "current_share": 0.101494229871,
      "psi": 2.16196712767e-05
    },
    {
      "bin": "(597.5241578099603, 608.9298454614161]",
      "reference_count": 12026,
      "reference_share": 0.100201636421,
      "current_count": 3023,
      "current_share": 0.100827162964,
      "psi": 3.89282252427e-06
    },
    {
      "bin": "(608.9298454614161, 617.9505335357475]",
      "reference_count": 11976,
      "reference_share": 0.0997850322452,
      "current_count": 2976,
      "current_share": 0.0992595557334,
      "psi": 2.7745160888e-06
    },
    {
      "bin": "(617.9505335357475, 624.5285676833211]",
      "reference_count": 12004,
      "reference_share": 0.100018330584,
      "current_count": 2982,
      "current_share": 0.0994596758055,
      "psi": 3.12912669298e-06
    },
    {
      "bin": "(624.5285676833211, 631.2130646175948]",
      "reference_count": 12003,
      "reference_share": 0.1000099985,
      "current_count": 3022,
      "current_share": 0.100793809619,
      "psi": 6.11903724385e-06
    },
    {
      "bin": "(631.2130646175948, 637.3138359931866]",
      "reference_count": 12006,
      "reference_share": 0.100034994751,
      "current_count": 2983,
      "current_share": 0.0994930291508,
      "psi": 2.94422235203e-06
    },
    {
      "bin": "(637.3138359931866, 642.0934990934246]",
      "reference_count": 12005,
      "reference_share": 0.100026662667,
      "current_count": 2914,
      "current_share": 0.0971916483223,
      "psi": 8.15123096441e-05
    },
    {
      "bin": "(642.0934990934246, inf]",
      "reference_count": 11990,
      "reference_share": 0.0999016814145,
      "current_count": 3114,
      "current_share": 0.10386231739,
      "psi": 0.000153988078403
    }
  ],
  "features": [
    {
      "feature": "RevolvingUtilizationOfUnsecuredLines",
      "iv": 1.11777863793,
      "decision": "Selected"
    },
    {
      "feature": "NumberOfTimes90DaysLate",
      "iv": 0.845835055389,
      "decision": "Selected"
    },
    {
      "feature": "NumberOfTime30-59DaysPastDueNotWorse",
      "iv": 0.731082911699,
      "decision": "Selected"
    },
    {
      "feature": "NumberOfTime60-89DaysPastDueNotWorse",
      "iv": 0.576205642388,
      "decision": "Selected"
    },
    {
      "feature": "age",
      "iv": 0.262371380686,
      "decision": "Selected"
    },
    {
      "feature": "NumberOfOpenCreditLinesAndLoans",
      "iv": 0.0958174979353,
      "decision": "Selected"
    },
    {
      "feature": "MonthlyIncome",
      "iv": 0.0763939540635,
      "decision": "Selected"
    },
    {
      "feature": "DebtRatio",
      "iv": 0.0694541619326,
      "decision": "Selected"
    },
    {
      "feature": "NumberRealEstateLoansOrLines",
      "iv": 0.0600315752959,
      "decision": "Selected"
    },
    {
      "feature": "NumberOfDependents",
      "iv": 0.0357765660329,
      "decision": "Selected"
    }
  ],
  "simulator": {
    "source": "synthetic",
    "base": 590.0979376710578,
    "scale": {
      "base_score": 600,
      "good_bad_odds": 20,
      "pdo": 20
    },
    "features": {
      "RevolvingUtilizationOfUnsecuredLines": {
        "cuts": [
          0.23676776921152554,
          0.3795928871208169,
          0.4820879620687164,
          0.6550726548021643,
          0.8247335416824957
        ],
        "points": [
          29.519299712435433,
          9.740692134203314,
          0.8938811670656904,
          -11.466843286202618,
          -27.949857129348334,
          -42.21727306898391,
          -0.0
        ]
      },
      "NumberOfTimes90DaysLate": {
        "cuts": [
          0.0,
          1.0
        ],
        "points": [
          8.278890502516784,
          -22.6706592698492,
          -41.135227571672324,
          -0.0
        ]
      },
      "NumberOfTime30-59DaysPastDueNotWorse": {
        "cuts": [
          0.0,
          1.0
        ],
        "points": [
          7.9476408295044365,
          -7.356588091670768,
          -22.296825556493815,
          -0.0
        ]
      },
      "NumberOfTime60-89DaysPastDueNotWorse": {
        "cuts": [
          0.0
        ],
        "points": [
          5.966757559487613,
          -23.222670952327572,
          -0.0
        ]
      },
      "DebtRatio": {
        "cuts": [
          0.08592930213399638,
          0.1239170944743644,
          0.31976642912470155,
          0.4465860199692333,
          0.9769248371824819
        ],
        "points": [
          11.439612395312698,
          8.168563678362899,
          2.090430532785381,
          -1.381327245781988,
          -4.2245361624709465,
          -10.309781955947626,
          -0.0
        ]
      },
      "MonthlyIncome": {
        "cuts": [
          2492.0,
          6431.0,
          8679.0,
          9953.0,
          11640.0
        ],
        "points": [
          -9.843133908703308,
          3.1244498107007557,
          -8.83701270538064,
          8.874021518011777,
          -11.3141471982234,
          8.09189470089885,
          6.960235815594568
        ]
      },
      "NumberOfDependents": {
        "cuts": [
          0.0,
          1.0,
          2.0
        ],
        "points": [
          4.143764931211448,
          -1.0800342709245256,
          -5.391727870123383,
          13.311688933521157,
          -18.350424461622456
        ]
      }
    }
  }
};
