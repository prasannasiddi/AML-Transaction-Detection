**# Banking Transaction & AML Fraud Detection — Learning Notes**



Updated: 12 December 2026 | Phases 1–8 completed



These consolidated notes reconstruct the verified project milestones and concepts from our working sessions. They are not a verbatim copy of the earlier local notes. Preserve your existing notes if they contain additional details.



**## 1. Project objective**

Supervised binary classification of suspicious transactions (\`is_suspicious\`: 0 or 1). Suspicion is not proof of fraud or money laundering. The project is an educational benchmark; dataset origin, labeling process and publication rights remain unverified.



**## 2. Environment setup**

Python 3.11.9, VS Code, Windows CMD. Project folder contains \`main.py\`, \`learning_notes.md\`, \`requirements.txt\`, \`data/AML_Suspicious_Transaction_Dataset.csv\` and \`venv/\`.



\`\`\`cmd

python -m venv venv

venv\Scripts\activate.bat

python -m pip install pandas numpy matplotlib seaborn scikit-learn

python -m pip freeze > requirements.txt

python main.py

\`\`\`

Pandas handles tabular data; NumPy handles numerical arrays; Matplotlib and Seaborn visualize data; scikit-learn provides preprocessing, splitting, estimators and metrics. A virtual environment isolates dependencies. Do not publish the virtual environment or sensitive data.



**## 3. Data loading and understanding**

\`pd.read_csv()\` loads a CSV into a DataFrame. \`head()\` previews rows; \`shape\` returns dimensions; \`columns.tolist()\` lists column names; \`dtypes\` reports types; \`info()\` reports non-null counts and types; \`describe()\` summarizes distributions. \`isnull().sum()\` counts missing values; \`duplicated().sum()\` counts repeated rows; \`nunique()\` counts distinct values; \`isin([0,1]).all()\` validates binary values.



Verified: 50,000 rows, 10 columns, zero missing values, zero duplicate rows and IDs. Eight candidate predictors, one identifier and one target.



\| Column | Role |

\|---|---|

\| transaction_id | Identifier, excluded |

\| account_age_days | Numerical |

\| transaction_amount | Numerical, currency unknown |

\| transaction_type | Nominal categorical |

\| device_type | Nominal categorical |

\| location_risk_score | Numerical, calculation unverified |

\| num_transactions_last_24h | Numerical, historical window must be verified |

\| is_international | Binary |

\| previous_suspicious_activity | Binary, historical provenance must be verified |

\| is_suspicious | Target |



Class counts: 35,548 non-suspicious (71.096%), 14,452 suspicious (28.904%). Ratio 2.46:1. A majority-only classifier has 71.096% full-dataset accuracy but zero suspicious recall.



**## 4. Exploratory data analysis**

Countplots show category counts; histograms show numerical distributions; KDE estimates density; boxplots summarize quartiles and potential outliers. \`groupby().agg()\` summarizes groups; \`crosstab()\` counts category combinations; normalized crosstabs show proportions; \`pd.cut()\` creates intervals. Suspicious rate = suspicious count / group count. Relative risk compares rates; odds ratio compares odds. Association does not imply causation.



Initial univariate exploration used the full dataset; detailed target relationships were subsequently investigated on training data only. Transaction amount is right-skewed; age, risk and frequency have near-zero skewness (not proof of normality). Transaction types and devices are approximately evenly represented.



Training target relationships:

\- Amount: suspicious median 1505.30 vs non-suspicious 1346.16.

\- Age group suspicious rates: 28.50–29.18%; weak individual relationship.

\- Risk >0.8: all 7,826 matching training records suspicious.

\- Frequency group rates: 27.76–29.36%; weak individual relationship.

\- Transaction type rates: 28.05–29.43%; device rates: 28.47–29.35%.

\- International: 33.19% suspicious vs 27.84% domestic.

\- Previous suspicious activity: 100% suspicious when 1 vs 21.19% when 0.



Pearson measures linear association; Spearman measures monotonic rank association. Neither establishes causality or model feature importance.



\| Feature | Pearson with target | Spearman |

\|---|---:|---:|

\| location_risk_score | 0.5325 | 0.5324 |

\| previous_suspicious_activity | 0.5165 | 0.5165 |

\| transaction_amount | 0.1063 | 0.0560 |

\| is_international | 0.0472 | 0.0472 |

\| num_transactions_last_24h | 0.0025 | 0.0025 |

\| account_age_days | -0.0004 | -0.0004 |



No numerical/binary input pair had absolute Pearson correlation >=0.8.



IQR = Q3 − Q1. Potential outliers fall below Q1 − 1.5×IQR or above Q3 + 1.5×IQR. Amount Q1=574.12, Q3=2790.705, IQR=2216.585, upper fence=6115.5825. There were 1,824 potential amount outliers (4.56% of training), including 895 suspicious records (49.07% suspicious rate versus 27.94% among other records). Retain them. Other three numerical features had no IQR outliers.



**## 5. Data cleaning and integrity**

All 50,000 records retained. Amounts positive, ages and frequencies nonnegative, risk within [0,1], binary values valid. No imputation, duplicate removal or resampling required so far. Original data preserved.



**### Rule reconstruction and leakage audit**

Training-only candidate rules: amount >10000 (251 matches), risk >0.8 (7826), previous suspicious activity ==1 (3914). Each had zero false positives. Combined OR rule: TN=28438, FP=0, FN=406, TP=11156; accuracy=98.985%, precision=100%, recall=96.4885%, F1=98.2129%. All 406 missed suspicious transactions were international and had amounts between 5005.29 and 9998.13. Adding the fourth rule (international AND amount >5000) gave TN=28438, FP=0, FN=0, TP=11562 on training data.



This is strong evidence of rule-like labels, not proof of their generation process or real-world predictive ability. The rules are dataset-specific hypotheses, not regulatory thresholds. Freeze the rule baseline before held-out evaluation. Verify risk score, historical activity and transaction frequency provenance. Compare models with and without rule-driving features. No account identifier or timestamp is available for grouped or chronological splitting.



Accuracy=(TP+TN)/N; precision=TP/(TP+FP); recall=TP/(TP+FN); F1=2×precision×recall/(precision+recall). Confusion matrix with labels [0,1] has rows actual and columns predicted. Zero-division handling avoids undefined metric errors.



**## 6. Train-test split**

\`\`\`python

X = df.drop(columns=['transaction_id', 'is_suspicious'])

y = df['is_suspicious']

X_train, X_test, y_train, y_test = train_test_split(

    X, y, test_size=0.2, random_state=42, stratify=y)

train_df = X_train.copy()

train_df['is_suspicious'] = y_train

\`\`\`

Stratification approximately preserves class proportions; random_state supports reproducibility. Training: 40,000 × 8, class counts 28,438/11,562. Testing: 10,000 × 8, counts 7,110/2,890. Zero overlapping row indices or exact feature combinations. No test transformation or model evaluation yet. Initial full-data EDA means the holdout was not entirely unseen descriptively.



**## 7. Phase 6 — Data preprocessing**

**### Step 1: Feature groups**

Four numerical features, two nominal categorical features, two binary features. Validate complete coverage, unique names, matching train/test schemas, numeric dtypes and binary values. Sets compare membership; list concatenation combines groups; \`assert\` stops execution if a condition fails.



**### Steps 2–3: One-hot encoding**

Nominal categories have no natural ranking. One-hot encoding avoids introducing artificial order. Transaction types: CASH_OUT, DEPOSIT, INTERNATIONAL_TRANSFER, PAYMENT, TRANSFER. Devices: ATM, Mobile, POS, Web. Five plus four = nine encoded columns. With four numerical and two binary features, total = 15.



\`\`\`python

one_hot_encoder = OneHotEncoder(handle_unknown='ignore',

    sparse_output=False, drop=None, dtype=np.int64)

encoded_train_categories = one_hot_encoder.fit_transform(X_train[categorical_features])

encoded_feature_names = one_hot_encoder.get_feature_names_out(categorical_features)

encoded_train_df = pd.DataFrame(encoded_train_categories,

    columns=encoded_feature_names, index=X_train.index)

X_train_encoded = pd.concat([X_train[numerical_features],

    encoded_train_df, X_train[binary_features]], axis=1)

\`\`\`

\`fit\` learns categories, \`transform\` applies them, \`fit_transform\` combines both. Unknown categories map to all zeros for that feature group. Dense output stores every value; sparse output saves storage for many zeros. \`drop=None\` retains all categories; full dummy encoding can introduce linear dependencies with an intercept, so consider estimator-specific needs. \`axis=1\` concatenates columns; matching indices preserve alignment. Verified 40,000×9 encoded and 40,000×15 combined, exactly two active encoded categories per training row, no missing values.



**### Step 4: Scaling investigation**

\| Feature | Min | Max | Mean | Median | Sample std | IQR |

\|---|---:|---:|---:|---:|---:|---:|

\| account_age_days | 10 | 4999 | 2504.4089 | 2512 | 1437.2174 | 2477 |

\| transaction_amount | 0.03 | 23482.74 | 1996.4755 | 1386.32 | 1990.3456 | 2216.585 |

\| location_risk_score | 0 | 1 | 0.5001 | 0.5 | 0.2888 | 0.5 |

\| num_transactions_last_24h | 1 | 49 | 24.9103 | 25 | 14.1279 | 24 |

Largest-to-smallest range ratio = 23482.71. No constant features. Scaling is useful for distance-based and optimization-sensitive models, generally unnecessary for tree models. Numerical range does not equal predictive importance.



**### Step 5: StandardScaler**

Formula z=(x−mean)/population standard deviation. \`StandardScaler().fit_transform(X_train[numerical_features])\`. Learned attributes \`mean\_\`, \`var\_\`, \`scale\_\`. Population std uses ddof=0; pandas defaults to ddof=1. Verified mean approximately zero, population std 1, skewness preserved for all four features. Amount population std=1990.320718. Negative zero is normal floating-point formatting.



**### Step 6: MinMaxScaler**

Formula (x−min)/(max−min). \`MinMaxScaler(feature_range=(0,1))\`. Attributes \`data_min\_\`, \`data_max\_\`, \`data_range\_\`, \`scale\_\`, \`min\_\` (additive offset). Verified training minimum 0 and maximum 1 for all four features. Amount scaled mean=0.085018; risk unchanged because its original range was already 0–1. Future values may exceed training output bounds; default clipping disabled. Extreme values compress ordinary observations.



**### Step 7: RobustScaler**

Formula (x−median)/(Q3−Q1). \`RobustScaler(quantile_range=(25,75), unit_variance=False)\`. Attributes \`center\_\` and \`scale\_\`. Verified all four medians 0 and IQRs 1. Amount scaled range −0.625417 to 9.968677. Less sensitive learned parameters, but does not remove outliers. All three scalers preserve skewness for these features; amount skewness=2.012571. A nonlinear transformation such as log1p may reduce skewness, subject to validation.



**### Step 8: ColumnTransformer**

Applies separate transformations to selected column groups and combines outputs. Each tuple contains (name, transformer, columns). \`passthrough\` retains selected values; \`remainder='drop'\` excludes unassigned columns; \`verbose_feature_names_out=False\` avoids prefixes. \`get_feature_names_out()\` retrieves output names. Verified automated StandardScaler configuration matches manual output. NumPy may promote integer columns to float when combining arrays.



**### Step 9: Pipeline**

Sequential operations in named steps. A preprocessing-only pipeline was fitted and verified; no classifier yet. \`clone()\` creates an unfitted estimator with identical configuration. \`named_steps\` accesses pipeline components; \`named_transformers\_\` accesses fitted column transformers. \`zip()\` pairs iterable elements; \`np.array_equal()\` checks exact equality; \`np.allclose()\` checks approximate numerical equality; \`np.isfinite()\` rejects NaN and infinity. \`type(obj).\_\_name\_\_\` retrieves class name. Fit preprocessing inside each cross-validation fold, not before cross-validation.



**### Step 10: Reusable preprocessing function**

\`\`\`python

def create_preprocessor(scaling_method='standard'):

    available_scalers = {

        'none': 'passthrough', 'standard': StandardScaler(),

        'minmax': MinMaxScaler(), 'robust': RobustScaler()

    }

    if scaling_method not in available_scalers:

        raise ValueError(f'Unsupported scaling method: {scaling_method}')

    return ColumnTransformer(transformers=[

        ('numerical', available_scalers[scaling_method], numerical_features),

        ('categorical', OneHotEncoder(handle_unknown='ignore',

            sparse_output=False, drop=None, dtype=np.int64), categorical_features),

        ('binary', 'passthrough', binary_features)

    ], remainder='drop', verbose_feature_names_out=False)

\`\`\`

\`def\` defines a function; default arguments apply when omitted; dictionary lookup selects a configuration; \`raise ValueError\` rejects invalid methods; \`return\` provides the object. \`all()\` requires every condition true; \`any()\` requires at least one.



Final validation: all four configurations produced 40,000×15, matched manual outputs, zero missing or duplicate feature names, all finite. Original train/test data preserved; no overlapping indices. Stored configurations are unfitted clones. No final scaler selected. No model trained. \`np.int64(15)\` is a NumPy integer representation, not an error.



**## 8. Interview revision questions**

\| Question | Answer |

\|---|---|

\| What is supervised learning? | Learning a mapping from inputs to labeled outputs. |

\| Why exclude transaction ID? | It identifies rows and may introduce spurious patterns. |

\| What is a DataFrame? | A labeled two-dimensional tabular structure. |

\| Attribute vs method? | An attribute stores or exposes a value; a method is callable. |

\| What is EDA? | Exploring data distributions, quality and relationships. |

\| Mean vs median? | Arithmetic average vs middle quantile. |

\| What is skewness? | A measure of distribution asymmetry. |

\| What is IQR? | Q3 minus Q1. |

\| Should all outliers be deleted? | No; investigate validity and predictive relevance. |

\| What is class imbalance? | Unequal target class frequencies. |

\| Why not accuracy alone? | It can conceal poor minority-class recall. |

\| What is stratification? | Preserving class proportions approximately across splits. |

\| What is data leakage? | Using information unavailable at prediction time or improperly shared across validation boundaries. |

\| Does perfect training accuracy prove generalization? | No. |

\| What is one-hot encoding? | Separate indicator columns for categories. |

\| Why avoid ordinal encoding for nominal categories? | It may introduce artificial numerical ordering. |

\| What does handle_unknown='ignore' do? | Encodes an unseen category as zeros for its group. |

\| What is feature scaling? | Adjusting numerical representation to comparable scales. |

\| Why scale KNN? | Distances depend on feature magnitudes. |

\| Do trees generally require scaling? | No. |

\| What is standardization? | Center by mean and divide by standard deviation. |

\| What is Min-Max scaling? | Rescale using training extrema. |

\| What is robust scaling? | Center by median and scale by quantile range. |

\| Which scaler is less sensitive to outliers? | RobustScaler. |

\| Does scaling remove skewness? | Not ordinary positive affine scaling. |

\| Can MinMaxScaler output exceed 1 on new data? | Yes, without clipping. |

\| What is ddof? | Delta degrees of freedom. |

\| Why use allclose? | Floating-point approximate comparison. |

\| What is ColumnTransformer? | Column-group-specific transformations. |

\| What is Pipeline? | Sequential estimator workflow. |

\| What does clone do? | Copies estimator configuration without fitted state. |

\| Why fit inside cross-validation? | Prevent validation-fold information influencing preprocessing. |

\| Why save the whole fitted pipeline? | Preserve consistent preprocessing and prediction. |

\| What is defensive programming? | Anticipating and handling invalid inputs. |

\| Why retain raw data? | Independent feature engineering and model comparisons. |



**## 9. Roadmap**

\- [x] 1 Environment setup

\- [x] 2 Data loading and understanding

\- [x] 3 Exploratory data analysis

\- [x] 4 Data cleaning and integrity

\- [x] 5 Train-test split

\- [x] 6 Data preprocessing (all ten steps)

\- [x] 7 Feature engineering (all nine steps)

\- [x] 8 Class imbalance handling (initial experiments and validation completed; model-based comparison pending)

\- [ ] 9 Model training

\- [ ] 10 Model evaluation

\- [ ] 11 Model comparison and optimization

\- [ ] 12 Model saving

\- [ ] 13 Application development

\- [ ] 14 GitHub and deployment



Next: Phase 9 — model training. Compare unresampled baselines and imbalance-handling strategies using leakage-safe pipelines. Reserve test data for final evaluation. Verify dataset provenance and publication permissions.



**## 10. Phase 7 — Feature engineering**



**### Step 1: Fundamentals**

Feature engineering changes the representation of existing information. It does not necessarily introduce independent information or improve predictive performance. Work on a copy of X_train, preserving its 40,000 rows and eight original features. Seven candidate features were proposed.



**### Steps 2–3: Log transformation and skewness**

\`\`\`python

feature_engineering_train = X_train.copy()

feature_engineering_train["log_transaction_amount"] = np.log1p(X_train["transaction_amount"])

\`\`\`

\`log1p(x)\` computes ln(1+x), with domain x > -1; \`expm1\` reverses it. It handles zero and compresses large positive values. Unlike ordinary scaling, it is nonlinear. Validate reconstruction with \`np.allclose\`, preserve indices and original columns, and check finite values.



\| Statistic | Original | Log transformed |

\|---|---:|---:|

\| Mean | 1996.475496 | 7.027937 |

\| Median | 1386.32 | 7.235129 |

\| Skewness | 2.012571 | -1.046507 |

\| IQR-flagged count | 1824 | 1001 |

\| IQR-flagged percentage | 4.56 | 2.5025 |

\| Pearson with target | 0.106271 | 0.054602 |

\| Spearman with target | 0.056008 | 0.056008 |



Absolute skewness decreased 48.0015%; the distribution remained highly left-skewed. IQR flags changed from upper-tail to lower-tail observations; no records were deleted. The rank order and Spearman correlation were preserved. Pearson measures linear association; Spearman measures monotonic rank association. Lower skewness does not prove better predictive performance.



**### Step 4: Interactions**

\`\`\`python

f = feature_engineering_train

f["amount_risk_interaction"] = f["transaction_amount"] \* f["location_risk_score"]

f["international_amount"] = f["transaction_amount"] \* f["is_international"]

f["amount_frequency_interaction"] = f["transaction_amount"] \* f["num_transactions_last_24h"]

\`\`\`

Pandas multiplies aligned Series elementwise. Boolean masks and \`.loc\` select domestic or international records; \`.iloc\` selects by position. The international amount equals zero for 32,019 domestic records and the original amount for 7,981 international records. Amount-frequency is not actual historical transaction volume. Risk score is not necessarily a probability.



\| Interaction | Pearson | Spearman | Skewness |

\|---|---:|---:|---:|

\| Amount-risk | .308663 | .276020 | 2.798472 |

\| International amount | .129163 | .057049 | 4.377877 |

\| Amount-frequency | .081182 | .044463 | 2.742739 |



All three were finite and nonnegative. Dataset grew to 40,000 x 12. Interaction terms can allow linear models to express joint effects; trees can often learn interactions through splits.



**### Step 5: Derived features**

\`\`\`python

f["account_age_years"] = f["account_age_days"] / 365.25

f["account_age_group"] = pd.cut(f["account_age_days"],

    bins=[0,365,1095,1825,3650,np.inf],

    labels=["0-1 years","1-3 years","3-5 years","5-10 years","10+ years"],

    include_lowest=True, ordered=True)

high_value_threshold = X_train["transaction_amount"].quantile(.95)

f["high_value_transaction"] = (f["transaction_amount"] > high_value_threshold).astype(int)

\`\`\`

\`pd.cut\` uses fixed intervals, right-inclusive by default; \`qcut\` uses quantiles. \`np.inf\` leaves the final interval open-ended. Boolean conversion produces 0/1. The percentile is learned from training data only, not an official AML threshold.



\| Age group | Count | Suspicious rate (%) |

\|---|---:|---:|

\| 0–1 years | 2824 | 29.1076 |

\| 1–3 years | 5866 | 28.5032 |

\| 3–5 years | 5767 | 28.7671 |

\| 5–10 years | 14831 | 29.1754 |

\| 10+ years | 10712 | 28.7715 |



Mean age 6.856698 years. Age days/years correlation 1.0. Threshold 5913.9835; 2,000 high-value records, 979 suspicious (48.95%); 38,000 remaining records, 10,583 suspicious (27.85%). Difference 21.1 percentage points. High value does not imply suspicious activity. Full dataset 40,000 x 15: 9 numerical, 3 categorical, 3 binary.



**### Step 6: Relevance and redundancy**

Filter methods rank features statistically; wrapper methods compare model performance across subsets; embedded methods select features during fitting. Mutual information (MI) estimates statistical dependence, including nonlinear relationships, without direction. \`mutual_info_classif\` accepts a discrete-feature mask. Categorical codes were used only for MI, not model inputs. Correlations for nominal categories were intentionally omitted (NaN).



\| Feature | Estimated MI |

\|---|---:|

\| location_risk_score | .313032 |

\| previous_suspicious_activity | .135326 |

\| account_age_days | .069993 |

\| amount_risk_interaction | .050624 |

\| international_amount | .020997 |

\| transaction_amount | .013200 |

\| log_transaction_amount | .013106 |

\| amount_frequency_interaction | .006454 |

\| high_value_transaction | .004698 |

\| is_international | .001092 |

\| num_transactions_last_24h | .000648 |

\| transaction_type | .000061 |

\| device_type | .000024 |

\| account_age_group | .000015 |

\| account_age_years | 0 |



Age days was treated as discrete with 4,988 unique values, age years as continuous. Different estimators and high-cardinality finite-sample bias explain why equivalent representations received different estimated MI scores; do not interpret age as the third most predictive feature. No constant features. Only age days/years exceeded absolute Pearson threshold .90. Provisionally exclude age years, preserving full 15-feature data and a separate 14-feature subset. No final feature selection.



**### Step 7: Ablation experiment preparation**

Ablation compares performance after removing or replacing information. Remove dependent engineered features as well as excluded source features. A dictionary maps each derived feature to its source columns; set intersection identifies dependencies. Current dependencies are direct, not recursive.



\| Configuration | Raw | Encoded |

\|---|---:|---:|

\| A Original baseline | 8 | 15 |

\| B Full engineered | 15 | 26 |

\| C Selected engineered | 14 | 25 |

\| D Without location risk | 12 | 23 |

\| E Without previous activity | 13 | 24 |

\| F Without risk and previous activity | 11 | 22 |

\| G Without unverified features | 9 | 20 |

\| H Without rule-driving features | 5 | 16 |

\| I Log amount replacement | 8 | 15 |



G removes risk, previous activity, frequency and dependent features. H removes amount, risk, international flag, previous activity and their derivatives, retaining age, transaction type, device type, frequency and age group. I replaces amount with log amount. All nine configurations validated on 40,000 rows. Actual model-based ablation remains pending. Use identical validation folds, model settings and metrics for controlled comparisons.



**### Step 8: Automated pipelines**

\`AMLFeatureEngineer(TransformerMixin, BaseEstimator)\` implements \`\_\_init\_\_\`, \`fit\`, \`transform\`, \`get_feature_names_out\`. Constructor parameters are stored unchanged for cloning. \`fit\` records input schema, selected output names and learns the percentile threshold only if required; returns self. \`transform\` checks fitted state and column order, copies input, calculates requested features and returns selected columns. \`check_is_fitted\` guards against premature transformation. Trailing underscores denote fitted attributes. \`clone\` copies configuration without learned state.



\`create_aml_feature_pipeline(selected_features, scaling_method)\` constructs a Pipeline with feature engineering followed by ColumnTransformer. Numerical columns use none, StandardScaler, MinMaxScaler or RobustScaler; categorical columns use OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop=None); binary columns pass through. Full encoded feature count is 9 numerical + 14 encoded categorical + 3 binary = 26. All nine StandardScaler configurations matched manual features. Store unfitted clones for future training. Fit the complete pipeline inside each validation fold, never precompute learned transformations across folds.



**### Step 9: Final validation**

Three synthetic transactions tested known and unknown categories and numerical values beyond observed training ranges.



\| Amount | Log amount | Amount-risk | Age group | High-value |

\|---:|---:|---:|---|---:|

\| 500 | 6.216606 | 100 | 0–1 years | 0 |

\| 7500 | 8.922792 | 4875 | 5–10 years | 1 |

\| 30000 | 10.308986 | 28500 | 10+ years | 1 |



All 36 combinations (9 configurations x 4 scalers) passed. Each scaler passed 9/9. Unknown transaction and device categories produced all-zero indicators in their respective groups. Repeated transformations matched; learned thresholds and output names were unchanged. MinMaxScaler can exceed 1 on unseen inputs without clipping. Synthetic inputs are software tests, not real transactions or predictions.



Independent threshold fitting: full training 5913.9835; lower amount subset 1285.9445; higher amount subset 7302.1895. All 36 stored pipelines are unfitted. Original train/test data and engineered data preserved, zero missing values, zero overlapping train/test indices, zero records removed. No held-out test transformation, resampling or predictive model training yet.



**## 11. Phase 7 interview revision**

\| Question | Answer |

\|---|---|

\| What is feature engineering? | Creating or transforming representations of input data. |

\| What is log1p? | Natural logarithm of one plus the input. |

\| What reverses log1p? | expm1. |

\| Does log transformation always remove skewness? | No. It may reduce or reverse skewness. |

\| Why did Spearman remain unchanged? | The monotonic transformation preserved ranks. |

\| What is an interaction feature? | A representation of the joint effect of inputs. |

\| What is vectorization? | Array or Series operations without explicit per-element Python loops. |

\| What is a Boolean mask? | Boolean values used to select observations. |

\| loc vs iloc? | Label or Boolean selection versus positional selection. |

\| What is binning? | Grouping numerical values into intervals. |

\| cut vs qcut? | Fixed intervals versus quantile-based intervals. |

\| What is a percentile? | A relative position in a distribution. |

\| Why learn the threshold on training data? | Avoid validation/test information influencing transformations. |

\| What is redundancy? | Identical or overlapping feature information. |

\| What is multicollinearity? | Linear dependency among predictors. |

\| Three selection methods? | Filter, wrapper, embedded. |

\| What is mutual information? | Statistical dependence between variables. |

\| Does MI give direction? | No. |

\| Why can high-cardinality MI be misleading? | Finite-sample estimation bias. |

\| Does correlation establish predictive value? | No; validate using models. |

\| What is feature ablation? | Removing features and comparing model performance. |

\| Why remove dependent features? | Avoid indirectly retaining excluded information. |

\| Does ablation prove causation? | No. |

\| What is a custom transformer? | A user-defined estimator-compatible transformation. |

\| What does BaseEstimator provide? | Standard estimator parameter management. |

\| What does TransformerMixin provide? | fit_transform functionality. |

\| What is inheritance? | Reusing behavior from parent classes. |

\| What is self? | Reference to the current object. |

\| Why return self from fit? | Estimator interface and method chaining. |

\| What does check_is_fitted do? | Checks required fitted state. |

\| What does clone do? | Creates an unfitted estimator with the same configuration. |

\| Why use a pipeline? | Consistent transformations and fold-local fitting. |

\| How are unseen categories handled? | All-zero indicators with handle_unknown=ignore. |

\| Can MinMaxScaler exceed 1? | Yes, on unseen values above the training maximum without clipping. |

\| Does pipeline validation prove accuracy? | No, it verifies transformation behavior. |

\| Why use synthetic inputs? | Exercise selected software behavior without using held-out data. |





**## 12. Phase 8 — Class imbalance handling**

**### Step 1: Inspect the training class distribution**

Class imbalance occurs when target classes have unequal frequencies. The training split contains 40,000 rows:

| Class | Meaning | Count | Percentage |
|---|---|---:|---:|
| 0 | Non-suspicious | 28,438 | 71.1% |
| 1 | Suspicious | 11,562 | 28.9% |

Majority class = 0; minority class = 1. Imbalance ratio = 28,438 / 11,562 = approximately 2.46:1. This is a moderate imbalance, not an extremely severe one. A classifier that predicts every row as class 0 would achieve 71.1% accuracy on this training split while detecting no suspicious transactions. Accuracy alone is therefore insufficient; recall, precision, F1 and the confusion matrix will matter during evaluation.

The class distribution was checked on `train_df`, not used to change the held-out test labels.

**### Step 2: Calculate balanced class weights**

Used `sklearn.utils.class_weight.compute_class_weight` with `class_weight="balanced"` and the training labels only.

Formula:

`weight(class) = number of training samples / (number of classes × samples in that class)`

| Class | Weight |
|---|---:|
| 0 — Non-suspicious | 0.7033 |
| 1 — Suspicious | 1.7298 |

The minority class receives approximately 2.46 times the weight of the majority class. During model fitting, class weighting increases the penalty associated with errors on class 1. It does not alter the number of rows or directly change the class distribution. These weights have been calculated but no model has yet been trained with them.

**### Step 3: Random oversampling**

Used `imblearn.over_sampling.RandomOverSampler` with `sampling_strategy="auto"` and `random_state=42`, applied to the original training features and target only.

| Class | Before | After |
|---|---:|---:|
| 0 | 28,438 | 28,438 |
| 1 | 11,562 | 28,438 |
| Total | 40,000 | 56,876 |

Random oversampling samples minority-class rows with replacement, duplicating existing examples until the classes are balanced. The resulting feature matrix has shape 56,876 × 8. It does not create new transaction patterns; repeated rows can increase overfitting risk. The original training data was retained separately.

**### Step 4: Random undersampling**

Used `imblearn.under_sampling.RandomUnderSampler` with `sampling_strategy="auto"` and `random_state=42`, applied independently to the original training data.

| Class | Before | After |
|---|---:|---:|
| 0 | 28,438 | 11,562 |
| 1 | 11,562 | 11,562 |
| Total | 40,000 | 23,124 |

Random undersampling removes randomly selected majority-class rows. It reduced the training set from 40,000 to 23,124 rows, removing 16,876 majority examples (approximately 42.19% of the original training set). It can discard useful information about legitimate transactions. The resulting feature matrix has shape 23,124 × 8.

**### Step 5: Compare the initial imbalance techniques**

| Strategy | Rows | Class 0 | Class 1 | Distribution balanced? |
|---|---:|---:|---:|---|
| Original | 40,000 | 28,438 | 11,562 | No |
| Random oversampling | 56,876 | 28,438 | 28,438 | Yes |
| Random undersampling | 23,124 | 11,562 | 11,562 | Yes |
| Class weighting | 40,000 | 28,438 | 11,562 | No; loss weighting changes |

Balancing the class counts is not proof of improved model quality. The approaches must be compared using the same validation procedure and suitable metrics.

**### Step 6: SMOTENC**

`imbalanced-learn` version 0.14.2 was installed and `SMOTENC` import availability was verified. SMOTENC (Synthetic Minority Over-sampling Technique for Nominal and Continuous features) generates synthetic minority examples while treating specified categorical columns as categorical rather than interpolating them as ordinary continuous values.

Categorical feature columns supplied to SMOTENC:
- `transaction_type` (column index 2)
- `device_type` (column index 3)
- `is_international` (column index 6)
- `previous_suspicious_activity` (column index 7)

The two binary columns were also treated as categorical. SMOTENC was applied to the original training data only, before one-hot encoding.

| Class | Before | After |
|---|---:|---:|
| 0 | 28,438 | 28,438 |
| 1 | 11,562 | 28,438 |
| Total | 40,000 | 56,876 |

The resulting feature matrix has shape 56,876 × 8. Validation performed in this run found:
- All generated categorical values belonged to the original training categories.
- No missing values were found in the numerical columns.
- Observed numerical ranges remained within the reported training ranges: account age 10–4,999 days; transaction amount 0.03–23,482.74; location risk score 0–1; transaction frequency 1–49.
- No non-integer values were found in `account_age_days` or `num_transactions_last_24h` in this generated sample.

These checks establish basic value validity for this run, not that every synthetic row represents a realistic transaction. The fact that no fractional integer-like values appeared is an observed result, not a general guarantee of SMOTENC. Synthetic data must be assessed for domain plausibility and leakage before it is used for model training.

**### Step 7: Compare resampled datasets**

A consolidated comparison verified the following shapes and class counts:

| Technique | Total rows | Features | Class 0 | Class 1 | Balanced? |
|---|---:|---:|---:|---:|---|
| Original | 40,000 | 8 | 28,438 | 11,562 | No |
| Random oversampling | 56,876 | 8 | 28,438 | 28,438 | Yes |
| Random undersampling | 23,124 | 8 | 11,562 | 11,562 | Yes |
| SMOTENC | 56,876 | 8 | 28,438 | 28,438 | Yes |

All four feature matrices retained the same eight columns in the same order. Row counts matched their target arrays. No resampler was given the test set.

**### Step 8: Prepare five training strategy configurations**

Five experiment configurations were prepared:

1. Baseline — original training data, no class weights.
2. Class weighting — original training data, `class_weight="balanced"` to be passed to a compatible estimator.
3. Random oversampling — oversampled training data.
4. Random undersampling — undersampled training data.
5. SMOTENC — SMOTENC-resampled training data.

The configuration dictionary contains the corresponding feature matrix, target vector and class-weight setting. Shapes were checked:
- Baseline: 40,000 × 8.
- Class weighting: 40,000 × 8.
- Random oversampling: 56,876 × 8.
- Random undersampling: 23,124 × 8.
- SMOTENC: 56,876 × 8.

These are prepared datasets/configurations, not trained models. The class-weight value `"balanced"` must be supplied to a compatible estimator's `class_weight` parameter; it is not itself a resampled dataset.

**### Step 9: Final validation**

The final Phase 8 assertions passed:
- Original training shape and class counts matched the expected 40,000 rows and 28,438/11,562 distribution.
- Random oversampling shape was 56,876 × 8 and its classes were balanced.
- Random undersampling shape was 23,124 × 8 and its classes were balanced.
- SMOTENC shape was 56,876 × 8 and its classes were balanced.
- All resampled matrices retained the same feature columns as the original training matrix.
- Feature/target lengths matched and no missing values were found in the checked matrices.
- Class 1 weight was greater than class 0 weight.
- All five strategy configurations were present.

The code also kept the original training data in separate variables and applied resampling only to the training data. The test data was not passed to any resampler. The final assertions did not independently snapshot and compare the test set before and after the full script; do not describe that as a formal immutability test.

**### Phase 8 limitations and precautions**

- No predictive model has been trained yet. There are no model precision, recall, F1, ROC-AUC, PR-AUC or held-out test results for these strategies.
- Do not choose a technique merely because it creates a 50:50 class distribution.
- Resampling must be performed inside each training fold, not before cross-validation. Otherwise duplicated or synthetic related examples can leak across training and validation folds.
- The held-out test set must remain untouched by resampling and must be used only for final evaluation after model and threshold choices are made.
- Preprocessing and feature engineering must be fitted within each training fold. For SMOTENC, resampling must occur before one-hot encoding, with the categorical columns explicitly identified.
- Class weighting is estimator-dependent. Use it only with models that support the relevant class-weight parameter, or use a supported sample-weight mechanism.
- `location_risk_score` and `previous_suspicious_activity` showed unusually strong target relationships in earlier analysis. Their source, calculation timing and availability at prediction time must be investigated. The dataset's label-generation process is unknown, so potential rule leakage remains a major concern.
- The initial resampling comparisons used the original eight raw features. They have not yet been integrated with the Phase 6 preprocessing or Phase 7 engineered-feature pipelines.
- No method has been selected as best. Compare all relevant approaches with identical folds, estimator settings and metrics.

**### Phase 8 interview revision**

| Question | Answer |
|---|---|
| What is class imbalance? | Unequal frequencies among target classes. |
| What is the majority class here? | Class 0, non-suspicious transactions. |
| What is the minority class here? | Class 1, suspicious transactions. |
| What is the training imbalance ratio? | Approximately 2.46:1. |
| Why is accuracy alone insufficient? | A majority-only classifier can achieve 71.1% accuracy while detecting no suspicious transactions. |
| What is class weighting? | Increasing or decreasing the loss contribution of each class during model fitting. |
| Does class weighting change row counts? | No. |
| What is random oversampling? | Duplicating minority-class examples with replacement. |
| What is random undersampling? | Removing randomly selected majority-class examples. |
| What is SMOTE? | Generating synthetic minority examples using neighboring minority samples. |
| What is SMOTENC? | A SMOTE variant designed for mixed nominal categorical and continuous features. |
| Why use SMOTENC instead of ordinary SMOTE on raw mixed data? | It handles designated categorical columns without treating their category codes as continuous measurements. |
| Why apply resampling only to training folds? | To prevent validation or test information from leaking into training. |
| Does a balanced dataset guarantee better recall or F1? | No; model performance must be measured. |
| Why retain the original dataset? | It provides a baseline and preserves all original training information. |
| What is the main risk of undersampling? | Removing useful majority-class examples. |
| What is the main risk of random oversampling? | Duplicated examples can encourage overfitting. |
| Are SMOTENC synthetic rows guaranteed to be realistic? | No; inspect domain validity and feature provenance. |


**## 13. Current limitations and next phase**

Eight of fourteen phases completed (approximately 57.1% by phase count). This is a phase-count estimate, not a measure of total project effort. Final scaler, feature subset and model are not selected. Dataset provenance, label-generation process and publication permissions remain unverified. Four reconstructed rules matched training labels perfectly; this is not proof of real-world generalization. Production input validation and moving the custom transformer to an importable module before serialization remain pending. No predictive model has been trained and no held-out test performance has been measured. Next: Phase 9 — model training. Build leakage-safe pipelines, compare unresampled baselines with class-weighted and resampled strategies, and apply resampling only inside training folds. Keep the test set reserved for final evaluation.
