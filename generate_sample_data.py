"""Generate a realistic sample housing dataset for testing the project."""

import numpy as np
import pandas as pd
import os

np.random.seed(42)
n = 500

MSZoning = np.random.choice(['RL', 'RM', 'C (all)', 'FV', 'RH'], n, p=[0.6, 0.2, 0.05, 0.1, 0.05])
LotArea = np.random.lognormal(9.5, 0.5, n).astype(int)
LotArea = np.clip(LotArea, 1500, 50000)
LotShape = np.random.choice(['Reg', 'IR1', 'IR2', 'IR3'], n, p=[0.6, 0.25, 0.1, 0.05])
LandContour = np.random.choice(['Lvl', 'Bnk', 'HLS', 'Low'], n, p=[0.7, 0.15, 0.1, 0.05])
Utilities = np.random.choice(['AllPub', 'NoSewr', 'NoSeWa'], n, p=[0.95, 0.04, 0.01])
LotConfig = np.random.choice(['Inside', 'Corner', 'CulDSac', 'FR2', 'FR3'], n, p=[0.6, 0.2, 0.08, 0.08, 0.04])
LandSlope = np.random.choice(['Gtl', 'Mod', 'Sev'], n, p=[0.8, 0.15, 0.05])
Neighborhood = np.random.choice([
    'CollgCr', 'Veenker', 'Crawfor', 'NoRidge', 'Mitchel',
    'Somerst', 'NWAmes', 'OldTown', 'BrkSide', 'Sawyer',
    'NridgHt', 'NAmes', 'Gilbert', 'SawyerW'
], n, p=[0.1, 0.05, 0.08, 0.07, 0.06, 0.09, 0.1, 0.08, 0.06, 0.08, 0.07, 0.08, 0.05, 0.03])
Condition1 = np.random.choice(['Norm', 'Feedr', 'PosN', 'Artery', 'RRNn'], n, p=[0.75, 0.1, 0.05, 0.05, 0.05])
BldgType = np.random.choice(['1Fam', '2FmCon', 'Duplex', 'TwnhsE', 'Twnhs'], n, p=[0.7, 0.05, 0.05, 0.1, 0.1])
HouseStyle = np.random.choice(['1Story', '1.5Fin', '1.5Unf', '2Story', '2.5Fin', '2.5Unf', 'SFoyer', 'SLvl'], n,
                              p=[0.3, 0.1, 0.05, 0.3, 0.05, 0.02, 0.08, 0.1])
OverallQual = np.random.choice(range(1, 11), n, p=[0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.18, 0.15, 0.12, 0.07])
OverallCond = np.random.choice(range(1, 11), n, p=[0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.18, 0.12, 0.06, 0.03])
YearBuilt = np.random.randint(1940, 2011, n)
YearRemodAdd = np.array([yb + np.random.randint(0, max(1, 2020 - yb)) for yb in YearBuilt])
YearRemodAdd = np.clip(YearRemodAdd, YearBuilt, 2010)
RoofStyle = np.random.choice(['Gable', 'Hip', 'Gambrel', 'Mansard', 'Flat', 'Shed'], n, p=[0.5, 0.3, 0.05, 0.05, 0.05, 0.05])
RoofMatl = np.random.choice(['CompShg', 'WdShngl', 'Metal', 'WdShake', 'Membran', 'ClyTile'], n, p=[0.7, 0.1, 0.05, 0.05, 0.05, 0.05])
Exterior1st = np.random.choice(['VinylSd', 'HdBoard', 'MetalSd', 'Wd Sdng', 'Plywood', 'BrkFace', 'CemntBd', 'AsbShng'], n,
                               p=[0.25, 0.2, 0.15, 0.15, 0.1, 0.05, 0.05, 0.05])
Exterior2nd = Exterior1st.copy()
ExterQual = np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po'], n, p=[0.1, 0.35, 0.4, 0.1, 0.05])
ExterCond = np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po'], n, p=[0.05, 0.25, 0.5, 0.15, 0.05])
Foundation = np.random.choice(['PConc', 'CBlock', 'BrkTil', 'Wood', 'Slab', 'Stone'], n, p=[0.4, 0.3, 0.1, 0.05, 0.1, 0.05])
BsmtQual = np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po', 'None'], n, p=[0.1, 0.25, 0.4, 0.1, 0.05, 0.1])
BsmtCond = np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po', 'None'], n, p=[0.05, 0.2, 0.45, 0.15, 0.05, 0.1])
BsmtExposure = np.random.choice(['Gd', 'Av', 'Mn', 'No', 'None'], n, p=[0.15, 0.15, 0.15, 0.35, 0.2])
BsmtFinType1 = np.random.choice(['GLQ', 'ALQ', 'BLQ', 'Rec', 'LwQ', 'Unf', 'None'], n, p=[0.2, 0.1, 0.1, 0.1, 0.05, 0.35, 0.1])
BsmtFinSF1 = np.where(BsmtFinType1 == 'None', 0, np.random.lognormal(5, 1, n)).astype(int)
BsmtFinSF1 = np.clip(BsmtFinSF1, 0, 3000)
BsmtFinType2 = np.random.choice(['GLQ', 'ALQ', 'BLQ', 'Rec', 'LwQ', 'Unf', 'None'], n, p=[0.05, 0.05, 0.05, 0.05, 0.05, 0.55, 0.2])
BsmtFinSF2 = np.where(BsmtFinType2 == 'None', 0, np.random.lognormal(3, 1, n)).astype(int)
BsmtFinSF2 = np.clip(BsmtFinSF2, 0, 1500)
BsmtUnfSF = np.random.lognormal(5.5, 0.8, n).astype(int)
BsmtUnfSF = np.clip(BsmtUnfSF, 0, 2500)
TotalBsmtSF = BsmtFinSF1 + BsmtFinSF2 + BsmtUnfSF
Heating = np.random.choice(['GasA', 'GasW', 'Grav', 'Wall', 'OthW', 'Floor'], n, p=[0.85, 0.05, 0.03, 0.03, 0.02, 0.02])
HeatingQC = np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po'], n, p=[0.2, 0.35, 0.3, 0.1, 0.05])
CentralAir = np.random.choice(['Y', 'N'], n, p=[0.9, 0.1])
Electrical = np.random.choice(['SBrkr', 'FuseA', 'FuseF', 'FuseP', 'Mix'], n, p=[0.7, 0.15, 0.08, 0.05, 0.02])
FirstFlrSF = np.random.lognormal(7, 0.3, n).astype(int)
FirstFlrSF = np.clip(FirstFlrSF, 400, 4000)
SecondFlrSF = np.where(HouseStyle == '1Story', 0, np.random.lognormal(5.5, 0.8, n)).astype(int)
SecondFlrSF = np.clip(SecondFlrSF, 0, 2500)
LowQualFinSF = np.random.choice([0, 0, 0, 0, 0, np.random.randint(1, 300)], n)
GrLivArea = FirstFlrSF + SecondFlrSF
BsmtFullBath = np.random.choice([0, 1, 2], n, p=[0.6, 0.3, 0.1])
BsmtHalfBath = np.random.choice([0, 1], n, p=[0.85, 0.15])
FullBath = np.random.choice([1, 2, 3, 4], n, p=[0.2, 0.5, 0.2, 0.1])
HalfBath = np.random.choice([0, 1, 2], n, p=[0.5, 0.4, 0.1])
BedroomAbvGr = np.random.choice([1, 2, 3, 4, 5, 6], n, p=[0.02, 0.08, 0.3, 0.35, 0.15, 0.1])
KitchenAbvGr = np.random.choice([1, 2, 3], n, p=[0.1, 0.8, 0.1])
KitchenQual = np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po'], n, p=[0.1, 0.35, 0.4, 0.1, 0.05])
TotRmsAbvGrd = np.random.choice(range(2, 14), n, p=[0.02, 0.03, 0.05, 0.08, 0.1, 0.12, 0.15, 0.12, 0.1, 0.08, 0.08, 0.07])
Functional = np.random.choice(['Typ', 'Min1', 'Min2', 'Mod', 'Maj1', 'Maj2', 'Sev', 'Sal'], n,
                              p=[0.75, 0.05, 0.05, 0.05, 0.03, 0.03, 0.02, 0.02])
Fireplaces = np.random.choice([0, 1, 2, 3], n, p=[0.3, 0.4, 0.2, 0.1])
FireplaceQu = np.where(Fireplaces == 0, 'None', np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po'], n, p=[0.1, 0.25, 0.4, 0.15, 0.1]))
GarageType = np.random.choice(['Attchd', 'Detchd', 'BuiltIn', 'Basment', 'CarPort', '2Types', 'None'], n,
                              p=[0.4, 0.15, 0.15, 0.05, 0.05, 0.05, 0.15])
GarageYrBlt = np.where(GarageType == 'None', np.nan, YearBuilt + np.random.randint(-5, 20, n))
GarageYrBlt = np.clip(GarageYrBlt, 1900, 2010)
GarageFinish = np.where(GarageType == 'None', 'None', np.random.choice(['Fin', 'RFn', 'Unf', 'None'], n, p=[0.3, 0.3, 0.3, 0.1]))
GarageCars = np.where(GarageType == 'None', 0, np.random.choice([1, 2, 3, 4], n, p=[0.1, 0.5, 0.3, 0.1]))
GarageArea = GarageCars * np.random.randint(200, 450, n)
GarageQual = np.where(GarageType == 'None', 'None', np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po', 'None'], n, p=[0.05, 0.15, 0.6, 0.1, 0.05, 0.05]))
GarageCond = np.where(GarageType == 'None', 'None', np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po', 'None'], n, p=[0.05, 0.15, 0.55, 0.15, 0.05, 0.05]))
PavedDrive = np.random.choice(['Y', 'P', 'N'], n, p=[0.8, 0.15, 0.05])
WoodDeckSF = np.random.choice([0, 0, np.random.randint(20, 600)], n, p=[0.4, 0.2, 0.4])
OpenPorchSF = np.random.choice([0, np.random.randint(20, 400)], n, p=[0.2, 0.8])
EnclosedPorch = np.random.choice([0, 0, 0, np.random.randint(20, 500)], n, p=[0.6, 0.1, 0.1, 0.2])
ThreeSsnPorch = np.random.choice([0, 0, np.random.randint(20, 400)], n, p=[0.85, 0.05, 0.1])
ScreenPorch = np.random.choice([0, 0, 0, np.random.randint(20, 400)], n, p=[0.7, 0.1, 0.1, 0.1])
PoolArea = np.random.choice([0, 0, 0, 0, 0, 0, 0, 0, np.random.randint(200, 800)], n)
PoolQC = np.where(PoolArea == 0, 'None', np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'None'], n, p=[0.1, 0.2, 0.3, 0.1, 0.3]))
Fence = np.random.choice(['GdPrv', 'MnPrv', 'GdWo', 'MnWw', 'None'], n, p=[0.1, 0.15, 0.05, 0.1, 0.6])
MiscFeature = np.random.choice(['Shed', 'Gar2', 'Othr', 'TenC', 'None'], n, p=[0.1, 0.02, 0.02, 0.01, 0.85])
MiscVal = np.where(MiscFeature == 'None', 0, np.random.randint(100, 15000, n))
MoSold = np.random.randint(1, 13, n)
YrSold = np.random.randint(2006, 2011, n)
SaleType = np.random.choice(['WD', 'New', 'COD', 'Con', 'ConLw', 'ConLI', 'CWD', 'Oth'], n,
                            p=[0.7, 0.05, 0.05, 0.03, 0.03, 0.02, 0.02, 0.1])
SaleCondition = np.random.choice(['Normal', 'Abnorml', 'Partial', 'AdjLand', 'Alloca', 'Family'], n,
                                 p=[0.7, 0.1, 0.08, 0.03, 0.05, 0.04])

base_price = 50000
base_price += OverallQual * 15000
base_price += OverallCond * 3000
base_price += GrLivArea * 50
base_price += TotalBsmtSF * 20
base_price += GarageArea * 25
base_price += LotArea * 2
base_price += FullBath * 5000
base_price += HalfBath * 3000
base_price += Fireplaces * 4000
base_price += (YrSold - YearBuilt) * 200
base_price += WoodDeckSF * 30
base_price += OpenPorchSF * 25

qual_bonus = {'Ex': 15000, 'Gd': 10000, 'TA': 5000, 'Fa': 0, 'Po': -5000}
base_price += np.array([qual_bonus.get(q, 0) for q in ExterQual])
base_price += np.array([qual_bonus.get(q, 0) for q in KitchenQual])
base_price += np.array([qual_bonus.get(q, 0) for q in BsmtQual])

neighborhood_effect = {
    'NridgHt': 20000, 'NoRidge': 15000, 'Somerst': 12000, 'CollgCr': 8000,
    'Crawfor': 7000, 'Gilbert': 3000, 'NWAmes': 2000, 'NAmes': 1000,
    'Mitchel': 0, 'SawyerW': 2000, 'Sawyer': -2000, 'OldTown': -3000,
    'BrkSide': -4000, 'Veenker': -1000
}
base_price += np.array([neighborhood_effect.get(n, 0) for n in Neighborhood])

noise = np.random.normal(0, base_price * 0.08)
SalePrice = (base_price + noise).clip(30000, 750000).astype(int)

df = pd.DataFrame({
    'MSZoning': MSZoning, 'LotArea': LotArea, 'LotShape': LotShape,
    'LandContour': LandContour, 'Utilities': Utilities, 'LotConfig': LotConfig,
    'LandSlope': LandSlope, 'Neighborhood': Neighborhood, 'Condition1': Condition1,
    'BldgType': BldgType, 'HouseStyle': HouseStyle, 'OverallQual': OverallQual,
    'OverallCond': OverallCond, 'YearBuilt': YearBuilt, 'YearRemodAdd': YearRemodAdd,
    'RoofStyle': RoofStyle, 'RoofMatl': RoofMatl, 'Exterior1st': Exterior1st,
    'Exterior2nd': Exterior2nd, 'ExterQual': ExterQual, 'ExterCond': ExterCond,
    'Foundation': Foundation, 'BsmtQual': BsmtQual, 'BsmtCond': BsmtCond,
    'BsmtExposure': BsmtExposure, 'BsmtFinType1': BsmtFinType1, 'BsmtFinSF1': BsmtFinSF1,
    'BsmtFinType2': BsmtFinType2, 'BsmtFinSF2': BsmtFinSF2, 'BsmtUnfSF': BsmtUnfSF,
    'TotalBsmtSF': TotalBsmtSF, 'Heating': Heating, 'HeatingQC': HeatingQC,
    'CentralAir': CentralAir, 'Electrical': Electrical, '1stFlrSF': FirstFlrSF,
    '2ndFlrSF': SecondFlrSF, 'LowQualFinSF': LowQualFinSF, 'GrLivArea': GrLivArea,
    'BsmtFullBath': BsmtFullBath, 'BsmtHalfBath': BsmtHalfBath, 'FullBath': FullBath,
    'HalfBath': HalfBath, 'BedroomAbvGr': BedroomAbvGr, 'KitchenAbvGr': KitchenAbvGr,
    'KitchenQual': KitchenQual, 'TotRmsAbvGrd': TotRmsAbvGrd, 'Functional': Functional,
    'Fireplaces': Fireplaces, 'FireplaceQu': FireplaceQu, 'GarageType': GarageType,
    'GarageYrBlt': GarageYrBlt, 'GarageFinish': GarageFinish, 'GarageCars': GarageCars,
    'GarageArea': GarageArea, 'GarageQual': GarageQual, 'GarageCond': GarageCond,
    'PavedDrive': PavedDrive, 'WoodDeckSF': WoodDeckSF, 'OpenPorchSF': OpenPorchSF,
    'EnclosedPorch': EnclosedPorch, '3SsnPorch': ThreeSsnPorch, 'ScreenPorch': ScreenPorch,
    'PoolArea': PoolArea, 'PoolQC': PoolQC, 'Fence': Fence, 'MiscFeature': MiscFeature,
    'MiscVal': MiscVal, 'MoSold': MoSold, 'YrSold': YrSold, 'SaleType': SaleType,
    'SaleCondition': SaleCondition, 'SalePrice': SalePrice
})

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, 'ames.csv')
df.to_csv(output_path, index=False)

print(f"Generated {len(df)} rows with {len(df.columns)} columns")
print(f"Target (SalePrice) range: ${df['SalePrice'].min():,} - ${df['SalePrice'].max():,}")
print(f"Numeric columns: {len(df.select_dtypes(include=['number']).columns)}")
print(f"Categorical columns: {len(df.select_dtypes(include=['object']).columns)}")
print(f"Saved to: {output_path}")
