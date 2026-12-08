"""Development-only audit, statistical tests and annotated risk profiles."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from .preprocessing import RowFeatures, FEATURES

COLORS = ['#176B87','#D45B34']

def plot_style():
    sns.set_theme(style='whitegrid',context='notebook',palette=COLORS)
    plt.rcParams.update({'figure.dpi':115,'savefig.dpi':145,'font.size':10,'axes.titleweight':'bold'})


def save_figure(fig,path):
    fig.tight_layout()
    fig.savefig(path,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def risk_table(frame,column):
    return (frame.assign(**{column:frame[column].fillna('Missing').astype(str)})
            .groupby(column,observed=True).TARGET.agg(count='size',defaults='sum',default_rate='mean').reset_index())


def audit_data(raw,development,output):
    output = Path(output)
    tables,figures = output/'tables',output/'figures'
    tables.mkdir(parents=True,exist_ok=True)
    figures.mkdir(parents=True,exist_ok=True)
    plot_style()
    clean = RowFeatures().fit_transform(development)
    clean['TARGET'] = development.TARGET.to_numpy()
    missing = development.drop(columns=['SK_ID_CURR','TARGET']).isna().mean().sort_values(ascending=False).rename('missing_fraction').to_frame()
    missing['mechanism_hypothesis'] = 'MCAR versus MAR not identifiable from observed data alone'
    for c in missing.index:
        if any(s in c for s in ['_AVG','_MODE','_MEDI']):
            missing.loc[c,'mechanism_hypothesis'] = 'Shared housing-block absence: structural/reporting hypothesis, not proved'
        elif c=='OWN_CAR_AGE':
            missing.loc[c,'mechanism_hypothesis'] = 'Structural hypothesis: car-age absence associated with no car ownership'
        elif c=='OCCUPATION_TYPE':
            missing.loc[c,'mechanism_hypothesis'] = 'MAR/structural hypothesis: retirement/nonemployment may explain absence'
    missing.to_csv(tables/'missingness.csv',index_label='feature')
    assoc = []
    for c in missing.index[missing.missing_fraction.between(.000001,.999999)]:
        ct = pd.crosstab(development[c].isna(),development.TARGET)
        chi,p,_,expected = chi2_contingency(ct,correction=False)
        assoc.append({'feature':c,'p_value':p,'missing_target0':float(development.loc[development.TARGET==0,c].isna().mean()),
                      'missing_target1':float(development.loc[development.TARGET==1,c].isna().mean()),'minimum_expected_count':float(expected.min())})
    associations = pd.DataFrame(assoc)
    if not associations.empty:
        associations['p_adjusted_bh'] = multipletests(associations.p_value,method='fdr_bh')[1]
    associations.to_csv(tables/'missingness_associations.csv',index=False)
    patterns = []
    for value, group in development.groupby('FLAG_OWN_CAR'):
        patterns.append({'condition':'FLAG_OWN_CAR='+str(value),'n':len(group),'own_car_age_missing':float(group.OWN_CAR_AGE.isna().mean())})
    for flag,group in development.groupby(development.DAYS_EMPLOYED==365243):
        patterns.append({'condition':'employment_sentinel='+str(flag),'n':len(group),'occupation_missing':float(group.OCCUPATION_TYPE.isna().mean())})
    pd.DataFrame(patterns).to_csv(tables/'structural_missingness_patterns.csv',index=False)
    counts = development.TARGET.value_counts().sort_index()
    majority = float(counts.max()/counts.sum())
    fig,ax = plt.subplots(figsize=(7,4))
    bars = ax.bar(['0: no payment difficulty','1: payment difficulty'],counts.values,color=COLORS)
    for bar,n in zip(bars,counts.values):
        ax.text(bar.get_x()+bar.get_width()/2,n,f'{n:,}\n{n/len(development):.2%}',ha='center',va='bottom')
    ax.set(ylim=(0,counts.max()*1.2),ylabel='Development applications',title=f'Majority-class accuracy = {majority:.2%}, with zero default recall')
    save_figure(fig,figures/'target_balance.png')
    fig,ax = plt.subplots(figsize=(9,6))
    top = missing.head(18).iloc[::-1]
    ax.barh(top.index,top.missing_fraction*100,color=COLORS[0])
    ax.axvline(65,ls='--',color=COLORS[1],label='65% fold-local drop threshold')
    ax.set(xlabel='Missing values (%), development only',title='Sparse housing variables dominate missingness',xlim=(0,100))
    ax.legend(loc='lower right')
    save_figure(fig,figures/'missingness.png')
    outliers = []
    for c in ['AMT_INCOME_TOTAL','AMT_CREDIT']:
        s = development[c].dropna()
        q1,q3 = s.quantile([.25,.75])
        hi = q3+1.5*(q3-q1)
        outliers.append({'feature':c,'median':s.median(),'q1':q1,'q3':q3,'iqr_upper':hi,
                         'above_iqr_upper':int((s>hi).sum()),'p005':s.quantile(.005),'p995':s.quantile(.995),'maximum':s.max()})
    pd.DataFrame(outliers).to_csv(tables/'amount_outliers.csv',index=False)
    distributions = [('AGE_YEARS',False),('EMPLOYMENT_YEARS',False),('AMT_INCOME_TOTAL',True),
                     ('AMT_CREDIT',True),('CREDIT_INCOME_RATIO',False),('EXT_SCORE_MEAN',False)]
    fig,axes = plt.subplots(2,3,figsize=(13,7))
    for ax,(c,log) in zip(axes.flat,distributions):
        data = clean[[c,'TARGET']].dropna().copy()
        upper = data[c].quantile(.995)
        data = data[data[c]<=upper]
        if log:
            data[c] = np.log1p(data[c].clip(lower=0))
        sns.histplot(data=data,x=c,hue='TARGET',stat='density',common_norm=False,bins=35,element='step',fill=False,ax=ax,palette=COLORS,legend=ax is axes[0,0])
        ax.set(title=('log1p ' if log else '')+c,xlabel=('log1p(amount)' if log else c),ylabel='Class-normalized density')
    fig.suptitle('Development distributions by target; upper 0.5% excluded for display only',y=1.02)
    save_figure(fig,figures/'continuous_profiles.png')
    categories = ['NAME_EDUCATION_TYPE','NAME_INCOME_TYPE','CODE_GENDER','NAME_HOUSING_TYPE']
    fig,axes = plt.subplots(2,2,figsize=(14,9))
    tests = []
    for ax,c in zip(axes.flat,categories):
        rates = risk_table(development,c).sort_values('default_rate')
        rates.to_csv(tables/('risk_'+c+'.csv'),index=False)
        ax.barh(rates[c],rates.default_rate*100,color=COLORS[0])
        for i,row in enumerate(rates.itertuples(index=False)):
            ax.text(row.default_rate*100+.2,i,f'n={row.count:,}',va='center',fontsize=8)
        ax.set(xlabel='Payment difficulty rate (%)',title=c,xlim=(0,max(rates.default_rate.max()*140,18)))
        ct = pd.crosstab(development[c].fillna('Missing'),development.TARGET)
        chi,p,_,expected = chi2_contingency(ct,correction=False)
        tests.append({'feature':c,'test':'Chi-square','n':int(ct.values.sum()),'statistic':chi,'p_value':p,
                      'effect_size':np.sqrt(chi/(ct.values.sum()*min(ct.shape[0]-1,ct.shape[1]-1))),
                      'effect_definition':"Cramer's V",'minimum_expected_count':expected.min()})
    fig.suptitle('Development category risk profiles; counts expose small groups',y=1.01)
    save_figure(fig,figures/'categorical_risk.png')
    for c,_ in distributions:
        one,zero = clean.loc[clean.TARGET==1,c].dropna(),clean.loc[clean.TARGET==0,c].dropna()
        stat,p = mannwhitneyu(one,zero,alternative='two-sided',method='asymptotic')
        tests.append({'feature':c,'test':'Mann-Whitney U','n':len(one)+len(zero),'statistic':stat,'p_value':p,
                      'effect_size':2*stat/(len(one)*len(zero))-1,'effect_definition':'rank-biserial: positive means higher in target 1',
                      'minimum_expected_count':np.nan})
    stats = pd.DataFrame(tests)
    stats['p_adjusted_bh'] = multipletests(stats.p_value,method='fdr_bh')[1]
    stats.to_csv(tables/'statistical_tests.csv',index=False)
    numeric = clean.select_dtypes(include='number')
    correlations = numeric.corr()['TARGET'].drop('TARGET').dropna().sort_values()
    correlations.rename('pearson_target_correlation').to_csv(tables/'target_correlations.csv',index_label='feature')
    signed = pd.concat([correlations.head(8),correlations.tail(8)])
    fig,ax = plt.subplots(figsize=(9,7))
    ax.barh(signed.index,signed.values,color=[COLORS[0] if v<0 else COLORS[1] for v in signed.values])
    ax.set(xlabel='Pearson correlation with TARGET',title='Signed development associations (not causal effects)')
    ax.axvline(0,color='black',lw=.7)
    save_figure(fig,figures/'target_correlations.png')
    selected = list(correlations.abs().nlargest(12).index)+['TARGET']
    fig,ax = plt.subplots(figsize=(11,9))
    sns.heatmap(numeric[selected].corr(),cmap='vlag',vmin=-1,vmax=1,annot=True,fmt='.2f',annot_kws={'fontsize':7},ax=ax)
    ax.set_title('Development multicollinearity: strongest target-associated numeric features')
    save_figure(fig,figures/'correlation_heatmap.png')
    pd.DataFrame([{'feature':k,'justification':v} for k,v in FEATURES.items()]).to_csv(tables/'engineered_features.csv',index=False)
    rare = {c:development[c].value_counts(dropna=False).tail(6).astype(int).to_dict() for c in categories+['ORGANIZATION_TYPE']}
    rare = {c:{str(k):int(v) for k,v in d.items()} for c,d in rare.items()}
    summary = {'development_rows':len(development),'development_target_counts':{str(k):int(v) for k,v in counts.items()},
               'default_prevalence':float(development.TARGET.mean()),'majority_accuracy':majority,
               'raw_duplicate_rows':int(raw.duplicated().sum()),'development_employment_sentinels':int((development.DAYS_EMPLOYED==365243).sum()),
               'development_xna_gender':int((development.CODE_GENDER=='XNA').sum()),'extreme_missing_columns':int((missing.missing_fraction>.65).sum()),
               'rare_categories':rare,'missingness_caveat':'Associations cannot prove MCAR/MAR; structural mechanisms are hypotheses supported by conditional absence patterns.',
               'statistical_caveat':'Large n can make small effects significant. Chi-square approximation is weaker for sparse expected cells; inspect minimum_expected_count. BH adjustment controls the tested family.'}
    (output/'audit.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    return summary
