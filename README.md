# Late Delivery Risk

Predicting at checkout whether an order will be delivered late, and pricing what to do about it.

**Headline:** Under assumed costs (\$20 per late order, \$10 per expedite), a two-part rule (expedite First Class, Second Class and afternoon Same Day orders) costs 15% less than expediting everything, and a tuned LightGBM can't beat it.

The rule flags 37.7% of orders and catches 58.9% of late deliveries (test set, 12,580 orders).

## Results

**1. Lateness is partly predictable at checkout, and only from two facts:** the shipping mode and, for Same Day orders, whether the order was placed at 12pm or later. Together they account for 90% of LightGBM's SHAP importance. No other feature (region, month, product, price, customer type) adds real signal.

**2. LightGBM does not find anything beyond a two-part rule.** Test set, newest 20% of orders:

| Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---|---|---|---|
| Always guess late | 57.3% | 57.3% | 100% | 0.500 |
| Shipping mode only (late if First or Second Class) | 69.8% | 88.9% | 54.0% | 0.748 |
| Logistic Regression | 70.8% | 89.2% | 55.8% | 0.751 |
| **Two-part rule** (First or Second Class, or Same Day from 12pm) | **72.9%** | **89.8%** | 59.5% | 0.779 |
| LightGBM (tuned) | 72.0% | 84.2% | **63.1%** | **0.783** |

The rule beats LightGBM on accuracy and precision. LightGBM's extra recall and its 0.004 ROC-AUC edge come from Standard Class flags that are barely better than chance: 41.5% of them are late, against a 39.1% late rate for that mode.

**3. The two-part rule saves 15% versus expediting everything.** Assuming a late order costs \$20 and expediting costs \$10, on 12,580 test orders:

| Policy | Test cost | Saved vs expedite all | Saved vs doing nothing |
|---|---|---|---|
| Expedite none | \$144,540 | −14.9% | 0% |
| Expedite all | \$125,800 | 0% | 13.0% |
| **Expedite by the two-part rule** | **\$106,860** | **15.1%** | **26.1%** |
| Expedite by LightGBM (threshold 0.55, chosen on validation) | \$106,990 | 15.0% | 26.0% |

**4. The best policy depends on the cost ratio (expedite cost / late cost), but it always expedites whole groups:**

| Cost ratio | Best policy |
|---|---|
| Below 0.4 | Expedite everything except Same Day orders placed before 12pm |
| 0.45 to 0.8 | The two-part rule |
| 0.85 to 0.95 | Only First Class and Same Day from 12pm (always late) |
| 1.0 or more | Expedite nothing |

**Caveat:** both strong signals look like artifacts of how this dataset was made. Every Same Day order ships exactly 12 hours after it is placed, and "late" counts calendar days, so an order placed at 12pm or later crosses midnight and is marked late. Every First Class order takes 2 days against a 1-day promise. Real data would be noisier, so the savings would likely be smaller.

## Key figures

**Shipping mode decides most of it.** First Class is late on every order and Second Class on 80%.

![Late rate by shipping mode](images/late_rate_by_shipping_mode.png)

**LightGBM relies on the same two facts.** Shipping mode and order hour dwarf every other feature.

![SHAP top drivers](images/shap_top_drivers.png)

**The cheapest threshold lands on the two-part rule.** On validation, the best LightGBM threshold (0.55) costs the same as the rule.

![Cost by threshold](images/cost_by_threshold.png)

**The best threshold follows the cost ratio.** It jumps where the cost ratio passes a group's late rate: 40% for Standard Class, 80% for Second Class.

![Stress test: best threshold by cost ratio](images/stress_test_threshold.png)

## Problem

Companies usually find out an order is late only after it's too late to fix. This project predicts lateness at the moment the customer places the order, using only information known at purchase. With an early warning, the company could expedite the order or warn the customer before it ships, instead of letting them assume it will arrive on time.

## Data

[DataCo Smart Supply Chain dataset](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis) (Kaggle). Each row is one item in an order. The target is `Late_delivery_risk` (1 = delivered late).

- Removed canceled and suspected-fraud orders, which never ship: 172,765 item rows, 62,897 orders, 57.3% late.
- Removed columns only known after shipping (leakage): `Delivery Status`, `Days for shipping (real)`, `shipping date (DateOrders)`, `Order Status`.
- Removed personal information: customer name, email, password, street, zipcode, and id.

## Approach

| Notebook | What it does |
|---|---|
| [01_setup](notebooks/01_setup.ipynb) | Loads the data and finds the leakage and personal-information columns |
| [02_EDA](notebooks/02_EDA.ipynb) | Finds what makes an order late: shipping mode has by far the biggest gap (40% to 100% late); region, month, and weekday move the late rate only a few points |
| [03_baseline](notebooks/03_baseline.ipynb) | Time-based split (oldest 80% of orders to train, newest 20% to test), feature selection, simple baselines, and logistic regression |
| [04_LightGBM](notebooks/04_LightGBM.ipynb) | LightGBM with light tuning on a validation set, results table, recall inside each shipping mode, the 12-hour shipping check, and a precision-recall curve |
| [05_explain_and_cost](notebooks/05_explain_and_cost.ipynb) | SHAP drivers, cost of each policy, the cheapest threshold on validation, and the cost stress test |

**Features (13), all known at purchase:**
- Categorical: Shipping Mode, payment Type, Customer Segment, Market, Order Region, Department Name, Category Name, Order Month, Order Weekday.
- Numeric: Order Hour, Product Price, Quantity, Discount Rate.

**Keeping the test set honest:**
- The split is by time, so the model is tested on orders placed after everything it learned from.
- All choices (features, LightGBM settings, cost threshold) were made on training or validation data. The test set was scored once.

**Other limitations:**
- From October 2017 the product catalog changes: 97% of test rows from then on have a product category never seen in training, and orders drop from about 3 items to 1. Scores held steady because the model relies on shipping mode, which didn't change.
- The \$20 late cost and \$10 expedite cost are assumptions, and expediting is assumed to always prevent lateness. The stress test shows how the answer changes with the costs.

## How to run

1. Download the dataset from Kaggle and put `DataCoSupplyChainDataset.csv` in `data/raw/archive/`.
2. Install the packages (Python 3.11):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the notebooks in order, 01 to 05.
