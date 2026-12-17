import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'house_data.csv'
FEATURES=['area_sqft','bedrooms','bathrooms','house_age_years','distance_city_km']
TARGET='price_lakhs'

def main():
    if not DATA.exists():
        raise FileNotFoundError(f'Missing {DATA.name}. Place the assigned dataset here or use the included sample.')
    df=pd.read_csv(DATA)
    print('Shape:',df.shape,'\nTypes:\n',df.dtypes,'\nFirst rows:\n',df.head())
    print('Missing values:\n',df.isna().sum(),'\nDuplicates:',df.duplicated().sum())
    df=df.drop_duplicates().copy()
    for col in FEATURES+[TARGET]: df[col]=pd.to_numeric(df[col],errors='coerce')
    df=df.dropna(subset=FEATURES+[TARGET])
    # Remove impossible domain values; retain plausible high/low prices for review.
    df=df[(df.area_sqft>0)&(df.bedrooms>=0)&(df.bathrooms>=0)&(df.house_age_years>=0)&(df.distance_city_km>=0)&(df.price_lakhs>0)].copy()
    df.to_csv(ROOT/'cleaned_houses.csv',index=False)
    print('\nSummary:\n',df[FEATURES+[TARGET]].agg(['mean','median','std']).T)
    print('\nOutlier fences (IQR):')
    for c in FEATURES+[TARGET]:
        q1,q3=df[c].quantile([.25,.75]); lo,hi=q1-1.5*(q3-q1),q3+1.5*(q3-q1)
        print(f'{c}: {((df[c]<lo)|(df[c]>hi)).sum()} outside [{lo:.2f}, {hi:.2f}]')
    fig,ax=plt.subplots(2,2,figsize=(12,9)); fig.suptitle('House Price Analysis (sample/assigned data)')
    sns.histplot(df[TARGET],kde=True,ax=ax[0,0],color='#2c7fb8'); ax[0,0].set_title('Price distribution')
    sns.scatterplot(data=df,x='area_sqft',y=TARGET,ax=ax[0,1],alpha=.7); ax[0,1].set_title('Area vs price')
    sns.scatterplot(data=df,x='distance_city_km',y=TARGET,ax=ax[1,0],alpha=.7,color='#41ab5d'); ax[1,0].set_title('Distance vs price')
    sns.heatmap(df[FEATURES+[TARGET]].corr(),annot=True,cmap='coolwarm',center=0,fmt='.2f',ax=ax[1,1]); ax[1,1].set_title('Correlation')
    fig.tight_layout(); fig.savefig(ROOT/'dashboard.png',dpi=170,bbox_inches='tight'); plt.close(fig)
    X=df[FEATURES]; y=df[TARGET]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)
    model=LinearRegression().fit(X_train,y_train); pred=model.predict(X_test)
    rmse=np.sqrt(mean_squared_error(y_test,pred)); r2=r2_score(y_test,pred)
    metrics={'MAE':mean_absolute_error(y_test,pred),'MSE':mean_squared_error(y_test,pred),'RMSE':rmse,'R2':r2}
    with open(ROOT/'evaluation_results.txt','w') as f:
        f.write('Holdout evaluation (80/20, random_state=42)\n')
        for k,v in metrics.items(): f.write(f'{k}: {v:.4f}\n')
        f.write('\nFeatures: '+', '.join(FEATURES)+'\n')
        f.write('Coefficients (lakhs per feature unit):\n')
        for k,v in zip(FEATURES,model.coef_): f.write(f'  {k}: {v:.4f}\n')
        f.write(f'Intercept: {model.intercept_:.4f}\n')
    print('Metrics:',metrics)
    print('Enter house details for estimate (Ctrl+C to exit).')
    try:
        vals=[float(input(f'{c}: ')) for c in FEATURES]
        print(f'Estimated price: {model.predict(pd.DataFrame([vals],columns=FEATURES))[0]:.2f} lakhs')
    except (EOFError,KeyboardInterrupt): print('\nPrediction prompt skipped.')
if __name__=='__main__': main()

