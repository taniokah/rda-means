"""Opt-in automatic configuration; all optimization uses the v0.4.0 adapter."""
from copy import deepcopy
from time import perf_counter
import numpy as np
from scipy import sparse
from . import _auto
from ._engine.block_plan import check_rows, gpu_budget, plan_blocks


def adapter(Legacy, BudgetExceededError, execution_context, score, nearest):
    class RDAMeans(Legacy):
        def __init__(self,n_clusters=8,*,init='k-means++',random_state=961501,time_budget_ms=1000,n_threads=1,warmup=True,device='cpu',gpu_mode='index',parallel_mode='native',backend='native',max_threads=None,max_memory_mb=None,max_gpu_memory_mb=None,policy='balanced',max_time_budget_ms=60000,gpu_block_rows='auto',csr_index='auto'):
            super().__init__(n_clusters,init=init,random_state=random_state,time_budget_ms=time_budget_ms,n_threads=n_threads,warmup=warmup,device=device,gpu_mode=gpu_mode,parallel_mode=parallel_mode,gpu_block_rows=gpu_block_rows,csr_index=csr_index)
            self.backend=backend; self.max_threads=max_threads; self.max_memory_mb=max_memory_mb; self.max_gpu_memory_mb=max_gpu_memory_mb; self.policy=policy; self.max_time_budget_ms=max_time_budget_ms

        def get_execution_report(self):
            """Detached JSON-compatible report, including after a failed fit."""
            if not hasattr(self,'execution_report_'):raise RuntimeError('Call fit first')
            return deepcopy(self.execution_report_)

        def _finish(self,r,start,error=None):
            stage=getattr(self,'stage_',None)
            if error is not None:
                reason='no_feasible_configuration' if isinstance(error,_auto.ResourceLimitError) else 'no_snapshot_within_budget' if isinstance(error,BudgetExceededError) else 'fit_error'
                r['error']=str(error)
            elif stage in _auto.INITIAL_STAGES:
                reason='initial_snapshot_only';r['warnings'].append('Only an initial snapshot was returned; increase the time budget.')
            else:reason='snapshot_returned_termination_unknown'
            duration=getattr(self,'engine_optimization_ms_',r.get('engine_optimization_ms'))
            deadline=getattr(self,'engine_deadline_ms_',r.get('engine_deadline_ms'))
            reached=bool(duration>=deadline) if duration is not None and deadline is not None else None
            if error is None and reason=='snapshot_returned_termination_unknown' and reached:
                reason='engine_deadline_reached_or_overrun'
            objective=float(self.inertia_) if hasattr(self,'inertia_') else None
            best=min([x['objective'] for x in r['objective_history']]+[objective]) if objective is not None else None
            r.update(elapsed_time_ms=(perf_counter()-start)*1000,snapshot_stage=stage,snapshot_time_ms=getattr(self,'time_ms_',None),selected_objective=objective,best_objective=best,engine_optimization_ms=duration,engine_deadline_ms=deadline,converged=None,budget_exhausted=True if isinstance(error,BudgetExceededError) else reached,termination_reason=reason)
            b=r.get('selected_time_budget_ms');r['wall_within_budget']=r['elapsed_time_ms']<=b if b is not None else None
            if getattr(self,'gpu_profile_',None) is not None:
                r['gpu_profile']=deepcopy(self.gpu_profile_)
                if self.gpu_profile_.get('oom_retries'):
                    r['warnings'].append('GPU allocation retry changed the original block plan. See gpu_profile.')
            r['requested_csr_index']=getattr(self,'csr_index','auto')
            r.update(getattr(self,'csr_index_report_',{}))
            r.setdefault('selected_csr_index',None)
            if r['selected_csr_index'] is not None:
                if r['requested_csr_index']=='auto' and (r.get('selected_device')=='cuda' or self.parallel_mode=='indexed'):
                    r['csr_index_reason']='CSR CUDA and indexed parallel paths retain linked postings.'
                r['selection_reasons'].append(r['csr_index_reason'])
            self.selected_csr_index_=r['selected_csr_index']
            self.execution_report_=r
            for key in ('selected_mode','selected_backend','selected_device','selected_threads','selected_time_budget_ms','termination_reason','converged','budget_exhausted','elapsed_time_ms','selection_time_ms','conversion_time_ms','best_objective','objective_history'):
                setattr(self,key+'_',deepcopy(r.get(key)))
            self.selection_reason_=tuple(r['selection_reasons'])
            self.optimization_time_ms_=r.get('engine_optimization_ms') # includes engine initialization and patch sync, excludes warmup and scoring

        def fit(self,X,*,checkpoints=None):
            start=perf_counter()
            for key in tuple(self.__dict__):
                if key.endswith('_'):del self.__dict__[key]
            r=dict(policy=self.policy,selection_reasons=[],warnings=[],selection_time_ms=0.,conversion_time_ms=0.,requested_time_budget_ms=self.time_budget_ms,objective_history=[],memory_limit_kind='estimated_not_enforced',deadline_kind='snapshot_not_wall')
            try:
                check_rows(self.gpu_block_rows)
                if self.gpu_block_rows != 'auto' and self.device not in ('cuda','gpu'):
                    raise ValueError('gpu_block_rows requires an explicit dense GPU device')
                if self.policy not in _auto.POLICIES:raise ValueError('policy=fast/balanced/quality')
                if self.backend not in ('native','auto','dense','csr'):raise ValueError('backend=native/auto/dense/csr')
                if self.device not in ('cpu','cuda','gpu','auto'):raise ValueError('device=cpu/cuda/gpu/auto')
                if self.gpu_mode not in ('index','both','dense','dense_rank') or self.parallel_mode not in ('native','indexed'):raise ValueError('Invalid gpu_mode or parallel_mode')
                if self.gpu_mode in ('dense','dense_rank') and self.device not in ('gpu','cuda'):
                    raise ValueError('Dense GPU mode needs explicit device=cuda or gpu')
                enabled=self.device=='cuda' and (self.gpu_mode in ('dense','dense_rank') or not sparse.issparse(X)) or self.backend!='native' or self.device in ('auto','gpu') or self.time_budget_ms=='auto' or any(v is not None for v in (self.max_threads,self.max_memory_mb,self.max_gpu_memory_mb))
                if not enabled and self.gpu_block_rows != 'auto':
                    raise ValueError('gpu_block_rows applies to dense GPU modes only')
                if not enabled:
                    # No change to the v0.4.0 fit path or defaults.
                    b=tuple(checkpoints) if checkpoints is not None else None
                    r.update(selected_backend='csr' if sparse.issparse(X) else 'dense',selected_device=self.device,selected_threads=int(self.n_threads) if isinstance(self.n_threads,(int,np.integer)) else None,selection_reasons=['Legacy/manual settings preserved.'],selection_model='native')
                    if b:r['selected_time_budget_ms']=float(max(b))
                    elif checkpoints is None:r['selected_time_budget_ms']=float(self.time_budget_ms)
                    z=perf_counter()
                    try:super().fit(X,checkpoints=b)
                    finally:r['engine_call_ms']=(perf_counter()-z)*1000
                    r['selected_mode']='gpu_'+self.gpu_mode if self.device=='cuda' else 'csr_parallel' if self.parallel_mode=='indexed' else r['selected_backend']+'_cpu'
                    r['objective_history']=[dict(time_ms=self.time_ms_,stage=self.stage_,objective=float(self.inertia_))]
                else:self._fit_auto(X,checkpoints,r,start)
                self._finish(r,start);return self
            except Exception as exc:
                self._finish(r,start,exc);raise

        def _fit_auto(self,X,checkpoints,r,start):
            if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) for v in (self.n_clusters,self.random_state,self.n_threads)):raise TypeError('n_clusters, random_state and n_threads must be integers')
            if not 0<=self.random_state<2**32 or self.n_threads<1:raise ValueError('Seed or thread count out of range')
            if self.init not in ('random','kmeans++','k-means++'):raise ValueError('Invalid init')
            if self.device in ('cuda','gpu') and self.parallel_mode=='indexed':raise ValueError('CUDA and indexed CPU are mutually exclusive')
            automatic=self.time_budget_ms=='auto'
            if checkpoints is not None and automatic:raise ValueError('Explicit checkpoints require a numeric time_budget_ms')
            cap=_auto.positive(self.max_time_budget_ms,'max_time_budget_ms')
            deadlines=tuple(sorted(set(_auto.positive(b,'checkpoint') for b in checkpoints))) if checkpoints is not None else None
            if deadlines is not None and not deadlines:raise ValueError('Empty checkpoints')
            b=cap if automatic else deadlines[-1] if deadlines else _auto.positive(self.time_budget_ms,'time_budget_ms')
            z=perf_counter();X=self._input(X,training=True);n,d=map(int,X.shape);k=int(self.n_clusters)
            guard=not automatic and b<=5
            origin,nnz,csr_bytes,source_bytes=_auto.metadata(X,scan=not guard);rho=nnz/(n*d) if nnz is not None else None
            avail=_auto.cpu_available();mem=_auto.memory_available()
            manual_threads=self.backend!='auto' and self.device!='auto' and self.max_threads!='auto'
            if self.max_threads is None:threads=int(self.n_threads) if manual_threads else max(1,int(.75*avail))
            elif self.max_threads=='auto':threads=max(1,int(.75*avail))
            else:
                if isinstance(self.max_threads,(bool,np.bool_)) or not isinstance(self.max_threads,(int,np.integer)) or self.max_threads<1:raise ValueError('max_threads must be a positive integer or auto')
                threads=int(self.max_threads)
            threads=min(threads,avail)
            if manual_threads and self.n_threads>threads:raise _auto.ResourceLimitError('Requested n_threads exceeds allowed threads')
            ram=int(.7*mem) if mem is not None else 512*_auto.MIB
            if self.max_memory_mb not in (None,'auto'):ram=min(ram,int(_auto.positive(self.max_memory_mb,'max_memory_mb')*_auto.MIB))
            if mem is None:r['warnings'].append('Available RAM unknown; conservative 512 MiB estimate used.')
            device='cuda' if self.device in ('cuda','gpu') else self.device
            gpu_mode=self.gpu_mode
            if device=='cuda' and gpu_mode=='index' and (self.backend=='dense' or
                    (self.backend=='native' and origin=='dense')):
                gpu_mode='dense'
            if self.gpu_block_rows != 'auto' and gpu_mode not in ('dense','dense_rank'):
                raise ValueError('gpu_block_rows applies to dense GPU modes only')
            if device=='cuda' and gpu_mode in ('dense','dense_rank') and self.backend=='csr':
                raise ValueError('Dense GPU mode cannot target the CSR backend')
            cp=None;vram=0
            if device=='cuda':
                cp,free=_auto.gpu_available()
                if cp is None:raise _auto.ResourceLimitError('CUDA requested but compatible CuPy/device unavailable')
                vram=int(.7*free)
                if self.max_gpu_memory_mb not in (None,'auto'):vram=min(vram,int(_auto.positive(self.max_gpu_memory_mb,'max_gpu_memory_mb')*_auto.MIB))
                if gpu_mode in ('dense','dense_rank'):
                    vram,_=gpu_budget(cp,free,vram)
            elif self.max_gpu_memory_mb not in (None,'auto'):_auto.positive(self.max_gpu_memory_mb,'max_gpu_memory_mb')
            r.update(input_format=origin,n_samples=n,n_features=d,n_clusters=k,nnz=nnz,density=rho,detected_cpu_threads=avail,allowed_cpu_threads=threads,available_ram_bytes=mem,allowed_ram_bytes=ram,allowed_vram_bytes=vram,selection_model='rule_guard5',short_time_guard=guard,density_scan_skipped=bool(guard and origin=='dense'),gpu_detection='not_probed_by_cpu_rule' if device=='auto' else ('available' if cp is not None else 'not_requested'))
            chosen,candidates,rejected,preferred=_auto.choose(n=n,d=d,k=k,rho=rho,csr_bytes=csr_bytes,source_bytes=source_bytes,origin=origin,budget=b,max_threads=threads,ram=ram,vram=vram,backend=self.backend,device=device,parallel_mode=self.parallel_mode,gpu_mode=gpu_mode,n_threads=self.n_threads,manual_threads=manual_threads,guard=guard,gpu_block_rows=self.gpu_block_rows)
            mode=chosen['mode'];dest='dense' if mode in ('dense_cpu','gpu_dense','gpu_dense_rank') else 'csr';t=chosen['threads'];dev='cuda' if mode.startswith('gpu') else 'cpu'
            r.update(selected_mode=mode,selected_backend=dest,selected_device=dev,selected_threads=t,estimated_ram_bytes=chosen['estimated_ram_bytes'],estimated_vram_bytes=chosen['estimated_vram_bytes'],feasible_candidates=candidates,rejected_candidates=rejected)
            r['selection_reasons'].append('5 ms guard: retain native format and avoid dense density scan.' if guard and self.backend in ('auto','native') else 'At <=50 ms prefer input format; otherwise prefer CSR at density <=10%, Dense above 10%.')
            r['selection_reasons'].append(f'Preferred {preferred}; selected {mode} / {t} CPU thread(s) within estimated limits.')
            if self.device=='auto':r['selection_reasons'].append('CPU preferred: Pilot 07 did not select GPU/CSR parallel; CUDA remains explicitly selectable.')
            if mode in ('gpu_dense','gpu_dense_rank'):
                r['selection_reasons'].append('Experimental dense CUDA scoring. Sequential CPU relocation and exact updates.')
                if automatic:
                    r['warnings'].append('Dense GPU time prediction uses the CPU calibration.')
            if automatic:
                budgets=[_auto.auto_budget(n,d,k,rho if rho is not None else 1.,self.init,mode,p,cap) for p in _auto.POLICIES]
                idx=list(_auto.POLICIES).index(self.policy);b=max(v[0] for v in budgets[:idx+1]);_,pred,request,factor=budgets[idx]
                request=max(v[2] for v in budgets[:idx+1]);r.update(predicted_required_ms=pred,time_safety_factor=factor,uncapped_time_budget_ms=request,auto_time_cap_ms=cap)
                r['selection_reasons'].append(f'{self.policy}: exploratory upper checkpoint-time estimate × {factor:g}, with minimum floor and cap; no new stopping rule.')
                if request>cap:r['warnings'].append('Automatic time budget capped; target quality may not be reached.')
                r['warnings'].append('Automatic time prediction calibrated on Pilot 02 CPU data, not independently validated; no quality guarantee.')
                deadlines=tuple(sorted({b*.25,b*.5,b}))
            elif deadlines is None:deadlines=(b,)
            r['selected_time_budget_ms']=b;r['selection_time_ms']=(perf_counter()-z)*1000
            z=perf_counter();Y=(X.toarray() if dest=='dense' else sparse.csr_matrix(X)) if dest!=origin else X
            r['conversion_time_ms']=(perf_counter()-z)*1000 if dest!=origin else 0.
            overhead=(perf_counter()-start)*1000;r['pre_engine_overhead_ms']=overhead;remaining=b-overhead;r['engine_time_budget_ms']=remaining
            if remaining<=0:raise BudgetExceededError('Selection/validation/conversion consumed snapshot budget')
            shifted={v:v-overhead for v in deadlines if v>overhead}
            engine=Legacy(k,init=self.init,random_state=int(self.random_state),time_budget_ms=remaining,n_threads=t,warmup=self.warmup,device=dev,gpu_mode=gpu_mode,parallel_mode='indexed' if mode=='csr_parallel' else 'native',csr_index=getattr(self,'csr_index','auto'))
            pool=None;old_limit=None;z=perf_counter()
            try:
                # The same global engine lock also serializes the GPU pool setting.
                with execution_context(t):
                    try:
                        if cp is not None:
                            pool=cp.get_default_memory_pool()
                            old_limit=pool.get_limit()
                            if mode in ('gpu_dense','gpu_dense_rank'):
                                free,_ = cp.cuda.runtime.memGetInfo()
                                vram,used = gpu_budget(cp,free,vram)
                                plan = plan_blocks(n,d,k,vram,self.gpu_block_rows,gpu_mode)
                                r.update(allowed_vram_bytes=vram,estimated_vram_bytes=plan['estimated_vram_bytes'],
                                         gpu_block_plan=plan)
                                r['selection_reasons'].append(
                                    f"Dense CUDA: {plan['block_rows']} rows per block, "
                                    f"{plan['blocks_per_call']} block(s), {plan['input_strategy']} input.")
                                engine.gpu_block_rows=self.gpu_block_rows
                                engine.gpu_budget_bytes=vram
                                pool.set_limit(size=used+vram)
                            else:
                                pool.set_limit(size=min(vram,old_limit) if old_limit else vram)
                        engine.fit(Y,checkpoints=tuple(shifted.values()))
                    finally:
                        if pool is not None and old_limit is not None:pool.set_limit(size=old_limit)
            finally:
                self.csr_index_report_=getattr(engine,'csr_index_report_',{})
                r['engine_call_ms']=(perf_counter()-z)*1000
                r['engine_optimization_ms']=getattr(engine,'engine_optimization_ms_',None)
                r['engine_deadline_ms']=getattr(engine,'engine_deadline_ms_',None)
            for key,val in engine.__dict__.items():
                if key.endswith('_'):self.__dict__[key]=val
            self.checkpoints_={v:engine.checkpoints_[shifted[v]] if v in shifted else dict(ready=False,time_ms=float('nan'),centers=None,stage='not_ready') for v in deadlines}
            r['snapshot_arrival_ms']=overhead+self.time_ms_;r['arrival_within_budget']=bool(r['snapshot_arrival_ms']<=b+1e-7)
            with execution_context(t):
                for v,s in self.checkpoints_.items():
                    if s['ready']:
                        obj=float(self.inertia_) if v==b else float(score(Y,s['centers'])*n)
                        r['objective_history'].append(dict(budget_ms=v,time_ms=float(s['time_ms']),stage=s['stage'],objective=obj))

        def predict(self,X):
            if not hasattr(self,'cluster_centers_'):raise RuntimeError('Fit a model first')
            X=self._input(X)
            if X.shape[1]!=self.n_features_in_:raise ValueError('Feature dimension mismatch')
            with execution_context(int(self.selected_threads_)):return nearest(X,self.cluster_centers_)
    # Ensure the public estimator is pickle-compatible despite the local factory.
    RDAMeans.__module__='rda_means.model';RDAMeans.__qualname__='RDAMeans'
    return RDAMeans
