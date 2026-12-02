"""Pennsylvania livability: reproducible OLS optimization experiment."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


FEATURES=['income','rent','home_value','unemployment','education','homeownership','poverty']
def collect(input_file='source_cities.csv'):
    # Preserve original file; remove incomplete cases rather than invent values.
    raw=pd.read_csv(input_file,dtype={'FIPS':str})
    mapping={'Median Household Income':'income','Median Gross Rent':'rent','Median Home Value':'home_value','Unemployment Rate':'unemployment',"Bachelor's Degree+ %":'education','Homeownership Rate':'homeownership','Poverty Rate':'poverty','Population':'population','Name':'city','FIPS':'geoid'}
    d=raw[list(mapping)].rename(columns=mapping).copy()
    for c in ['unemployment','education','homeownership','poverty']:
        d[c]=100*d[c]
    d=d.replace([np.inf,-np.inf],np.nan).dropna()
    d=d[(d.population>=1000)&(d.income>0)&(d.rent>0)&(d.home_value>0)]
    d=d[d[['unemployment','education','homeownership','poverty']].apply(lambda c:c.between(0,100)).all(axis=1)]
    assert d.geoid.is_unique and len(d)>=200
    return d.reset_index(drop=True)

def target(d):
    # Fixed, transparent preference index, not a survey measure. Nonlinear ratios
    # make regression approximation nontrivial rather than an exact identity.
    clip=lambda x:np.clip(x,0,1)
    return 100*(.20*clip(d.income/150000)+.20*clip(1-12*d.rent/d.income/.5)+.10*clip(1-d.home_value/d.income/8)+.15*clip(1-d.unemployment/15)+.15*clip(d.education/80)+.10*clip(d.homeownership/100)+.10*clip(1-d.poverty/40))

def design(a): return np.column_stack((np.ones(len(a)),a))
def mse(X,y,w): return np.mean((X@w-y)**2)
def fit(X,y,method,max_iter=20000):
    n=len(y); H=2*X.T@X/n; b=2*X.T@y/n
    optimum=np.linalg.lstsq(X,y,rcond=None)[0]; floor=mse(X,y,optimum)
    L=np.linalg.eigvalsh(H)[-1]; eta=.9/L
    w=np.zeros(X.shape[1]); v=w.copy(); s=w.copy(); hist=[mse(X,y,w)]
    threshold=1e-6*max(1,hist[0]-floor)
    for t in range(1,max_iter+1):
        g=H@w-b
        if method=='GD': w-=eta*g
        elif method=='Newton': w-=np.linalg.solve(H,g)
        elif method=='Momentum': v=.9*v+eta*g; w-=v
        elif method=='Adam':
            v=.9*v+.1*g; s=.999*s+.001*g*g
            w-=.05*(v/(1-.9**t))/(np.sqrt(s/(1-.999**t))+1e-8)
        hist.append(mse(X,y,w))
        if hist[-1]-floor<=threshold: break
    return w,np.array(hist),hist[-1]-floor<=threshold

def table(d):
    return '| '+' | '.join(map(str,d.columns))+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(f'{x:.6g}' if isinstance(x,(float,np.floating)) else str(x) for x in row)+' |' for row in d.itertuples(index=False,name=None))

def experiment(d,out,is_demo):
    out.mkdir(exist_ok=True); d=d.copy(); d['livability']=target(d); d.to_csv(out/'cities.csv',index=False)
    a=d[FEATURES].to_numpy(); y=d.livability.to_numpy(); idx=np.random.default_rng(42).permutation(len(d)); train,test=idx[:int(.8*len(d))],idx[int(.8*len(d)):]
    mu=a[train].mean(0); sd=a[train].std(0); raw=design(a); std=design((a-mu)/sd)
    X=std[train]; Y=y[train]; normal=np.linalg.solve(X.T@X,X.T@Y); rawcoef=np.r_[normal[0]-np.sum(normal[1:]*mu/sd),normal[1:]/sd]
    raw_direct=np.linalg.solve(raw[train].T@raw[train],raw[train].T@Y)
    assert np.allclose(raw_direct,rawcoef,rtol=1e-5,atol=1e-7)
    rows=[['Closed-form OLS','standardized',0,mse(X,Y,normal),mse(std[test],y[test],normal),True]]; histories={}
    for label,mat,method in [('Raw GD',raw,'GD'),('Raw Newton',raw,'Newton'),('Standardized GD',std,'GD'),('Momentum',std,'Momentum'),('Adam',std,'Adam')]:
        w,h,ok=fit(mat[train],Y,method); histories[label]=h; rows.append([label,'raw' if mat is raw else 'standardized',len(h)-1,h[-1],mse(mat[test],y[test],w),ok])
    results=pd.DataFrame(rows,columns=['Method','Scale','Updates','Train MSE','Test MSE','Reached tolerance']); results.to_csv(out/'performance.csv',index=False)
    stats=d[FEATURES+['livability']].describe().T; stats.to_csv(out/'summary.csv'); corr=d[FEATURES+['livability']].corr(); corr.to_csv(out/'correlation.csv')
    co=pd.DataFrame({'Feature':['Intercept']+FEATURES,'Raw coefficient':rawcoef,'Standardized coefficient':normal}); co.to_csv(out/'coefficients.csv',index=False)
    d['prediction']=std@normal; ranking=d.sort_values('prediction',ascending=False); ranking.to_csv(out/'ranking.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(corr)),corr.columns,rotation=45,ha='right'); ax.set_yticks(range(len(corr)),corr.columns); fig.colorbar(im); fig.tight_layout(); fig.savefig(out/'correlation.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));
    for name,h in histories.items(): ax.plot(np.arange(len(h)),h,label=name)
    ax.set_xscale('symlog',linthresh=1); ax.set_yscale('log'); ax.set(xlabel='Updates (symlog scale)',ylabel='Training MSE',title='Optimization convergence'); ax.legend(); fig.tight_layout(); fig.savefig(out/'convergence.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.barh(results.Method,results['Train MSE']); ax.set_xscale('log'); ax.set(xlabel='Final training MSE (log scale)'); fig.tight_layout(); fig.savefig(out/'performance.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.barh(results.Method,results.Updates); ax.set_xscale('symlog',linthresh=1); ax.set(xlabel='Number of updates (symlog scale)'); fig.tight_layout(); fig.savefig(out/'iterations.png',dpi=150); plt.close(fig)
    toy=design(np.array([[0,0],[1,0],[0,1],[1,1],[2,1]],float)); ty=toy@np.array([3,2,-1]); tw=np.linalg.solve(toy.T@toy,toy.T@ty); tr=[['OLS',*tw,0,mse(toy,ty,tw)]]
    fig,ax=plt.subplots(figsize=(7,4))
    for m in ['GD','Newton','Momentum','Adam']:
        w,h,ok=fit(toy,ty,m); tr.append([m,*w,len(h)-1,h[-1]])
        ax.plot(np.arange(len(h)),np.maximum(h,1e-30),label=m)
    ax.set(xlabel="Updates",ylabel="Toy training MSE",yscale="log",xscale="symlog"); ax.legend(); fig.tight_layout(); fig.savefig(out/"toy_convergence.png",dpi=150); plt.close(fig)
    toys=pd.DataFrame(tr,columns=['Method','Intercept','w1','w2','Updates','MSE']); toys.to_csv(out/'toy.csv',index=False)
    histories=pd.DataFrame({k:pd.Series(v) for k,v in histories.items()}); histories.to_csv(out/'histories.csv',index_label='iteration')
    best=ranking.iloc[0]; contributions=normal[1:]*(best[FEATURES].astype(float).to_numpy()-mu)/sd
    index_best=ranking.loc[ranking.livability.idxmax()]
    source_count=len(pd.read_csv(args.input)) if not is_demo else len(d)
    pop_eligible=int((pd.read_csv(args.input).Population>=1000).sum()) if not is_demo else len(d)
    report=f'''# Best City to Live in Pennsylvania: An Optimization and Regression Modeling Study

**Group members:** Sanat Juneja and Istibshar Billah  
**Course:** MATH 225, Penn State Abington  
**Professor:** Janghoon Yang  
**Due date:** December 6, 2026  
**Data status:** {'SYNTHETIC DEMONSTRATION ONLY — not valid Pennsylvania findings. Run without --demo for the real report.' if is_demo else '2020–2024 American Community Survey five-year estimates, Pennsylvania Census places, distributed by USA State Stats.'}

## 1. Project description
The objective is to model a defined livability index and compare numerical methods for least squares. Best means the largest predicted score under the preferences specified here, not a universally superior place. The data source is USA State Stats, citing U.S. Census Bureau ACS five-year detailed tables, covering incorporated places and census-designated places in Pennsylvania. The actual data source for this run is {'a seeded artificial dataset' if is_demo else 'the uploaded USA State Stats CSV ({source_count:,} original rows), with complete cases and population of at least 1,000'}; {len(d)} observations and seven predictors were used.

| Feature | Unit | Reason |
|---|---|---|
| Income | dollars/year | purchasing power |
| Rent | dollars/month | rental costs |
| Home value | dollars | ownership costs |
| Unemployment | percent of civilian labor force | job opportunity proxy |
| Education | percent of adults 25+ with bachelor’s or higher | educational attainment proxy |
| Homeownership | percent of occupied housing units | housing tenure stability proxy |
| Poverty | percent of population with poverty status determined | economic hardship |

Population is used only for filtering, not prediction. The target is a constructed score, not observed satisfaction. Each component is clipped to [0,1]. Let C denote clipping. The score is 100 times the following sum: 0.20 C(income/150000) + 0.20 C(1−12 rent/income/0.5) + 0.10 C(1−home value/income/8) + 0.15 C(1−unemployment/15) + 0.15 C(education/80) + 0.10 C(homeownership/100) + 0.10 C(1−poverty/40). The weights and thresholds are judgment calls, chosen before fitting. The ratios are aggregate proxies, not actual household budgets. Nonlinear clipping and affordability ratios mean linear OLS approximates rather than exactly reproduces the index.

## 2. Mathematical modeling and OLS formulation
### 2.1 Problem definition
Given seven measured variables, predict a continuous score. The model is ŷ = w₀ + Σⱼ wⱼxⱼ.
### 2.2 Matrix representation
Let X be an n × 8 matrix with a leading column of ones and seven feature columns, w an 8 × 1 vector and y an n × 1 vector. Then ŷ = Xw and residual e = Xw − y.
### 2.3 Objective
Minimize J(w) = (1/n)(Xw − y)ᵀ(Xw − y). Expanding gives (wᵀXᵀXw − 2wᵀXᵀy + yᵀy)/n. Differentiation gives ∇J = (2/n)Xᵀ(Xw − y) and H = (2/n)XᵀX.
### 2.4 Closed form
Setting the gradient to zero yields XᵀXw = Xᵀy. With full column rank, XᵀX is positive definite and w* = (XᵀX)⁻¹Xᵀy. The code solves the linear system directly rather than explicitly inverting it. A least-squares reference is also used for convergence checks. Raw and standardized closed-form predictions agree within floating-point precision.

## 3. Optimization algorithms
### 3.1 Gradient descent
w(t+1) = w(t) − η∇J(w(t)). We use η = 0.9/λmax(H), which is within the stable interval (0,2/λmax). Small eigenvalues make progress slow even with a stable rate.
### 3.2 Newton's method
w(t+1) = w(t) − H⁻¹∇J(w(t)). Substitution gives w(t+1) = (XᵀX)⁻¹Xᵀy, so a full-rank quadratic reaches its minimum in one exact update. The implementation solves HΔ = g.
### 3.3 Momentum gradient descent
v(t+1) = 0.9v(t) + ηg(t); w(t+1) = w(t) − v(t+1). Momentum accumulates gradients and may overshoot. It is an accelerated first-order method with a fixed learning rate rather than a coordinate-adaptive rate; it is explicitly among the assignment's allowed methods.
### 3.4 Adam
m(t)=0.9m(t−1)+0.1g(t); v(t)=0.999v(t−1)+0.001g(t)² (elementwise). Bias correction divides m and v by 1−0.9ᵗ and 1−0.999ᵗ, respectively. Update w by subtracting 0.05 m̂/(√v̂+10⁻⁸). All weights and accumulator states start at zero.

## 4. Verification using toy examples
Five input pairs are (0,0), (1,0), (0,1), (1,1), (2,1); the corresponding targets are 3, 5, 2, 4, 6. The exact model is 3+2x₁−x₂. The normal equations are [[5,4,3],[4,6,3],[3,3,3]]w=[20,21,12]ᵀ. The methods below recover approximately (3,2,−1), with Newton recovering it in one update. Nonzero iterative residuals arise from the stopping tolerance.

{table(toys)}

![Toy example convergence](toy_convergence.png)

## 5. Numerical experiments
### 5.1 Dataset description
Of the {source_count:,} source records, {pop_eligible:,} meet the population threshold, and {len(d):,} also have complete and valid predictor data. Thus {source_count-len(d):,} records are excluded in total. No missing values were imputed. Rates were converted from proportions to percentage points. An 80/20 random split with seed 42 uses {len(train)} training and {len(test)} testing observations. The target uses fixed thresholds, while standardization uses only training means and population standard deviations. Summary statistics describe the entire cleaned sample.

{table(stats.reset_index().rename(columns={'index':'Variable'}))}

![Pearson correlation matrix](correlation.png)

The full numeric correlation matrix is in correlation.csv. Income has a correlation of {corr.loc["income","livability"]:.3f} with the target; poverty has a correlation of {corr.loc["poverty","livability"]:.3f}. Income and home value correlate at {corr.loc["income","home_value"]:.3f}, indicating potential multicollinearity. Pearson coefficients describe linear association, not causation.

### 5.2 Model without standardization
The raw design retains dollars and percentages. Its Hessian condition number is {np.linalg.cond(2*raw[train].T@raw[train]/len(train)):.4g}. Raw GD must use a small step due to the large monetary variables. Raw Newton uses curvature information directly.
### 5.3 Model with standardization
For each feature, z=(x−μ)/σ; the intercept remains one. The standardized Hessian condition number is {np.linalg.cond(2*X.T@X/len(train)):.4g}. Standardized GD, momentum and Adam use the same standardized design for a fair comparison.
### 5.4 Convergence analysis
The stopping rule is J−J* ≤ 10⁻⁶ max(1,J(0)−J*), with a maximum of 20,000 updates. This is a benchmark against the known optimum, not a general production stopping rule. Iteration zero is included in every history. Closed form has no iterative updates.

![Convergence curves](convergence.png)

### 5.5 Performance comparison
{table(results)}

![Final training MSE](performance.png)

![Update counts](iterations.png)

An unreached tolerance means the reported update count is a cap, not a convergence time. MSE is in squared score points. Test errors assess approximation of the defined index, not independent evidence of actual livability.

## 6. Discussion
### 6.1 Dataset and feature selection
The variables cover economic resources, housing, employment, education and housing tenure. Income and poverty can correlate strongly; rent and home value may also move together. This can create multicollinearity and make individual slopes sensitive to the sample. The largest absolute standardized slope here is {FEATURES[np.argmax(abs(normal[1:]))]}, but that is conditional association within this specific model.
### 6.2 OLS modeling results
{table(co)}

Raw slopes are the predicted point change per unit holding the other variables fixed. For example, an additional $10,000 in median income corresponds to {rawcoef[1]*10000:.2f} predicted points, while an additional $100 in monthly rent corresponds to {rawcoef[2]*100:.2f} points. A one-percentage-point rise in unemployment corresponds to {rawcoef[4]:.2f} points. Standardized slopes give the change for one training standard deviation. A negative housing slope is consistent with affordability preferences, but the observed conditional coefficients depend on correlations and the nonlinear target. The intercept on the standardized scale is the predicted score at the training means.
### 6.3 Optimization methods
In this experiment, Newton reached the minimum after one update, with training MSE {results.iloc[2]["Train MSE"]:.4f}. Among standardized first-order methods, momentum was fastest ({results.iloc[4].Updates} updates), followed by gradient descent ({results.iloc[3].Updates}) and Adam ({results.iloc[5].Updates}). Raw gradient descent did not reach tolerance after {results.iloc[1].Updates:,} updates. Newton requires one update in exact arithmetic because the Hessian is constant. Closed-form and Newton should have essentially identical minimum training MSE. Standardized GD has a stable monotone loss under the selected step size; momentum and Adam can oscillate, and their speed depends on hyperparameters. The table distinguishes achieved tolerance from capped runs. Iteration count is not wall-clock cost: Newton solves an 8 × 8 system, while first-order updates avoid this solve.
### 6.4 Standardization
Standardization changes the geometry of the objective and typically improves conditioning. It also makes feature slopes comparable by a one-standard-deviation change. It does not change the column space or the exact optimum predictions when an intercept is included; differences in finite-iteration test MSE reflect convergence rather than an inherently better OLS model. Raw coefficients follow wⱼ=βⱼ/σⱼ and w₀=β₀−Σβⱼμⱼ/σⱼ.
### 6.5 Best city
{'No Pennsylvania city can be named from this artificial run. The following ranking is a software demonstration only.' if is_demo else 'The highest predicted score among eligible Census places is '+str(best.city)+'.'} Its median household income is ${best.income:,.0f}, median monthly rent is ${best.rent:,.0f}, bachelor’s attainment is {best.education:.2f}%, and homeownership is {best.homeownership:.2f}%. The leading observation has predicted score {best.prediction:.3f} and target score {best.livability:.3f}. Its three largest absolute contributions relative to the training mean are {', '.join(f'{FEATURES[i]} ({contributions[i]:+.2f} points)' for i in np.argsort(abs(contributions))[-3:][::-1])}.

{table(ranking[['city','prediction','livability']].head(10))}

The highest constructed target score actually belongs to {index_best.city} ({index_best.livability:.2f}), rather than {best.city}. The difference illustrates linear extrapolation and saturation in the nonlinear index; the fitted ranking should not be mistaken for the target ranking. The score favors the chosen priorities; a person with different preferences may choose differently. The ranking uses the fitted training model applied to all eligible observations, including training observations.
### 6.6 Limitations and ethics
Crime, healthcare access, school performance, air quality, amenities, commute time and transit are absent. Education is attainment rather than school quality. Race and ethnicity fields were deliberately excluded because they are not valid measures of livability. Homeownership is a contested proxy because renters can enjoy high quality of life. ACS estimates have sampling uncertainty and overlapping reference periods; small places can have wide margins of error. Complete-case and population filters can exclude rural areas. The model is linear, has no causal interpretation and may extrapolate outside the 0–100 index. The target is constructed from the predictors, so high accuracy is partly by design and cannot validate genuine resident wellbeing. Avoid using this ranking to stigmatize communities or allocate resources without independent evidence.

## 7. Conclusions
OLS can be derived from multivariable calculus and solved through matrix operations. Newton exploits constant curvature, and first-order methods benefit from well-scaled inputs. The main challenges are incomplete data, conditioning, and defining a defensible score. A future study should use an independent satisfaction target, uncertainty estimates and sensitivity analysis over preference weights.

**AI usage declaration:** ChatGPT assisted with source selection, score design, mathematical derivations, Python implementation, figures and drafting. Group members should independently verify the data, run the code, review the results, and disclose their actual contributions. No claim of equal group contribution is made here.

## References
- USA State Stats, Pennsylvania data downloads (uploaded CSV): https://usastatestats.com/states/pennsylvania/#downloads
- U.S. Census Bureau, 2020–2024 ACS five-year detailed tables: https://api.census.gov/data/2024/acs/acs5.html
- ACS variable definitions: https://api.census.gov/data/2024/acs/acs5/variables.html
- Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. https://arxiv.org/abs/1412.6980
'''
    (out/'REPORT.md').write_text(report)
    print(results.to_string(index=False)); print('Leading observation:',best.city)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',default='source_cities.csv'); args=p.parse_args()
    experiment(collect(args.input),Path('results'),False)
