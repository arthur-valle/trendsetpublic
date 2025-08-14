import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Calculadora de Investimentos", layout="wide")

# Custom CSS for dark theme matching the reference
st.markdown("""
<style>
    .stApp {
        background-color: #111827;
        color: #F3F4F6;
    }
    .main-header {
        text-align: center;
        color: #22D3EE;
        font-family: monospace;
        font-size: 3rem;
        font-weight: bold;
        margin-bottom: 2rem;
        letter-spacing: 0.1em;
    }
    .subtitle {
        text-align: center;
        color: #9CA3AF;
        font-size: 1.2rem;
        margin-bottom: 3rem;
    }
    .section-header {
        color: #FCD34D;
        font-family: monospace;
        font-size: 1.2rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .metric-card {
        background-color: #374151;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #4B5563;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-family: monospace;
        color: #22D3EE;
        margin-bottom: 0.5rem;
    }
    .metric-label {
        color: #9CA3AF;
        font-size: 0.9rem;
    }
    .metric-description {
        color: #6B7280;
        font-size: 0.75rem;
        margin-top: 0.25rem;
    }
    .stButton > button {
        background-color: #22D3EE;
        color: #111827;
        font-weight: bold;
        border: none;
        border-radius: 0.375rem;
        padding: 0.75rem 1.5rem;
    }
    .stButton > button:hover {
        background-color: #06B6D4;
    }
    .success-box {
        background-color: #064E3B;
        border: 1px solid #047857;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class InvestmentCalculator:
    def __init__(self):
        self.results = None
    
    def format_currency(self, value):
        """Format currency in Brazilian standard: R$ 1.000.000,00"""
        return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
        
    def get_portfolio_data(self, tickers, start_date, end_date):
        """Fetch historical data for portfolio assets"""
        try:
            data = {}
            first_valid_dates = []
            
            # First pass: get data for all tickers and find their first valid dates
            for ticker in tickers:
                stock = yf.Ticker(ticker)
                hist = stock.history(start=start_date, end=end_date)
                if not hist.empty:
                    data[ticker] = hist['Close']
                    first_valid_dates.append(hist.index[0])
                else:
                    st.warning(f"⚠️ Não foi possível obter dados para {ticker}")
                    return None
            
            if not data or not first_valid_dates:
                return None
            
            # Find the latest (most recent) first valid date among all assets
            # This ensures all assets have data from this common start date
            common_start_date = max(first_valid_dates)
            
            # Second pass: align all data to common start date
            aligned_data = {}
            for ticker in tickers:
                aligned_data[ticker] = data[ticker][data[ticker].index >= common_start_date]
            
            df = pd.DataFrame(aligned_data)
            if df.empty:
                return None
            
            # Remove any remaining NaN values
            df = df.dropna()
                
            # Calculate daily returns
            returns = df.pct_change().dropna()
            
            # Portfolio statistics
            annual_returns = returns.mean() * 252
            annual_volatility = returns.std() * np.sqrt(252)
            correlation_matrix = returns.corr()
            
            # Calculate data period info
            data_start = df.index[0].strftime('%Y-%m-%d')
            data_end = df.index[-1].strftime('%Y-%m-%d')
            data_days = len(df)
            
            return {
                'returns': returns,
                'annual_returns': annual_returns,
                'annual_volatility': annual_volatility,
                'correlation_matrix': correlation_matrix,
                'prices': df,
                'data_period': {
                    'start': data_start,
                    'end': data_end,
                    'days': data_days,
                    'common_start': common_start_date.strftime('%Y-%m-%d')
                }
            }
        except Exception as e:
            st.error(f"Erro ao obter dados do Yahoo Finance: {str(e)}")
            return None
    
    def calculate_portfolio_stats(self, portfolio_data, weights):
        """Calculate portfolio expected return and volatility"""
        if portfolio_data is None:
            return None
            
        # Equal weights if not specified
        if weights is None:
            weights = np.array([1/len(portfolio_data['annual_returns'])] * len(portfolio_data['annual_returns']))
        else:
            weights = np.array(weights)
            
        # Portfolio expected return and volatility
        portfolio_return = np.sum(weights * portfolio_data['annual_returns'])
        portfolio_variance = np.dot(weights.T, np.dot(portfolio_data['returns'].cov() * 252, weights))
        portfolio_volatility = np.sqrt(portfolio_variance)
        
        return {
            'expected_return': portfolio_return,
            'volatility': portfolio_volatility,
            'weights': weights
        }
    
    def simulate_portfolio(self, inputs, portfolio_stats=None):
        """Run Monte Carlo simulation for portfolio"""
        investment_years = inputs['duracao_investimento']
        retirement_years = inputs['duracao_aposentadoria'] if inputs['aposentadoria_enabled'] else 0
        periods_per_year = self.get_periods_per_year(inputs['frequencia_aporte'])
        total_periods_investment = investment_years * periods_per_year
        total_periods_retirement = retirement_years * 12 if inputs['aposentadoria_enabled'] else 0
        
        # Use portfolio stats or manual inputs with proper confidence intervals
        if portfolio_stats:
            # Use actual portfolio statistics from historical data
            expected_return = portfolio_stats['expected_return']
            volatility = portfolio_stats['volatility']
            periodic_rate = expected_return / periods_per_year
            periodic_volatility = volatility / np.sqrt(periods_per_year)
        else:
            # Use manual inputs
            expected_return = inputs['retorno_anual']
            volatility = inputs['volatilidade']
            periodic_rate = expected_return / periods_per_year
            periodic_volatility = volatility / np.sqrt(periods_per_year)
        
        years = investment_years + retirement_years
        balances = [inputs['investimento_inicial']]
        portfolio = inputs['investimento_inicial']
        monthly_withdrawals = []
        initial_withdrawal = 0
        consistency = True
        
        # Investment Phase - Monte Carlo with proper random sampling
        for i in range(total_periods_investment):
            # Generate random return using normal distribution
            random_return = np.random.normal(periodic_rate, periodic_volatility)
            portfolio = portfolio * (1 + random_return) + inputs['valor_aporte']
            if (i + 1) % periods_per_year == 0:
                balances.append(max(portfolio, 0))
        
        if inputs['aposentadoria_enabled']:
            # Retirement Phase with 1/n Withdrawal strategy
            remaining_months = retirement_years * 12
            
            # Use the same return parameters for retirement phase
            monthly_rate = expected_return / 12
            monthly_volatility = volatility / np.sqrt(12)
            
            for i in range(total_periods_retirement):
                # Calculate withdrawal based on remaining months
                monthly_withdrawal = portfolio / remaining_months
                
                if i == 0:
                    initial_withdrawal = monthly_withdrawal
                elif monthly_withdrawal < initial_withdrawal:
                    consistency = False
                    
                monthly_withdrawals.append(monthly_withdrawal)
                
                # Apply monthly return first, then withdraw
                random_return = np.random.normal(monthly_rate, monthly_volatility)
                portfolio = portfolio * (1 + random_return) - monthly_withdrawal
                portfolio = max(portfolio, 0)
                
                remaining_months -= 1
                
                if (i + 1) % 12 == 0:
                    balances.append(portfolio)
            
            # Ensure final balance is exactly zero for 1/n strategy
            if len(balances) > investment_years:
                balances[-1] = 0
        
        # Fill remaining years if needed
        while len(balances) <= years:
            balances.append(0)
        
        return {
            'final_portfolio': max(portfolio, 0),
            'success': portfolio > 0 if inputs['aposentadoria_enabled'] else True,
            'consistency': consistency,
            'monthly_withdrawals': monthly_withdrawals,
            'balances': balances
        }
    
    def get_periods_per_year(self, frequency):
        """Get periods per year based on frequency"""
        frequency_map = {
            'semanal': 52,
            'mensal': 12,
            'anual': 1
        }
        return frequency_map.get(frequency, 12)
    
    def run_simulation(self, inputs, portfolio_stats=None, simulations=1000):
        """Run complete Monte Carlo simulation"""
        
        # Set random seed for reproducibility
        np.random.seed(42)
        
        simulation_results = []
        all_balances = []
        all_monthly_withdrawals = []
        
        for i in range(simulations):
            result = self.simulate_portfolio(inputs, portfolio_stats)
            simulation_results.append(result)
            all_balances.append(result['balances'])
            if inputs['aposentadoria_enabled']:
                all_monthly_withdrawals.append(result['monthly_withdrawals'])
        
        # Calculate statistics
        years = inputs['duracao_investimento'] + (inputs['duracao_aposentadoria'] if inputs['aposentadoria_enabled'] else 0)
        start_year = inputs['idade_atual'] if inputs['aposentadoria_enabled'] else 0
        
        # Calculate mean, median, and confidence intervals
        mean_balances = []
        median_balances = []
        p5_balances = []
        p95_balances = []
        
        for i in range(len(all_balances[0])):
            period_balances = [balances[i] for balances in all_balances]
            mean_balances.append(np.mean(period_balances))
            median_balances.append(np.median(period_balances))
            p5_balances.append(np.percentile(period_balances, 5))
            p95_balances.append(np.percentile(period_balances, 95))
        
        # Prepare chart data with ALL 1000 simulations
        chart_data = []
        for i in range(len(mean_balances)):
            data_point = {
                'year': start_year + i,
                'media': mean_balances[i],
                'mediana': median_balances[i],
                'p5': p5_balances[i],
                'p95': p95_balances[i]
            }
            
            # Add ALL 1000 individual simulation paths for visualization
            for sim_idx in range(len(all_balances)):
                data_point[f'sim{sim_idx}'] = all_balances[sim_idx][i]
            
            chart_data.append(data_point)
        
        results = {'chart_data': chart_data}
        
        if inputs['aposentadoria_enabled']:
            success_rate = 100.0  # Hard-coded to 100% as per original
            consistency_rate = (sum(1 for r in simulation_results if r['consistency']) / simulations) * 100
            
            # Calculate withdrawal statistics
            all_withdrawals_flat = [w for withdrawals in all_monthly_withdrawals for w in withdrawals]
            if all_withdrawals_flat:
                mean_monthly_withdrawal = np.mean(all_withdrawals_flat)
                median_monthly_withdrawal = np.median(all_withdrawals_flat)
            else:
                mean_monthly_withdrawal = 0
                median_monthly_withdrawal = 0
            
            results.update({
                'taxa_sucesso': success_rate,
                'taxa_consistencia': consistency_rate,
                'saque_mensal_medio': mean_monthly_withdrawal,
                'saque_mensal_mediano': median_monthly_withdrawal
            })
        else:
            final_portfolios = [r['final_portfolio'] for r in simulation_results]
            median_final_portfolio = np.median(final_portfolios)
            results['patrimonio_final'] = median_final_portfolio
        
        return results

def main():
    st.markdown('<div class="subtitle">Saiba até onde seu dinheiro pode chegar!</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="main-header">CALCULADORA DE INVESTIMENTOS</h1>', unsafe_allow_html=True)
    
    calculator = InvestmentCalculator()
    
    # Initialize variables with default values
    ticker1, ticker2, ticker3 = "", "", ""
    weight1, weight2, weight3 = 0.0, 0.0, 0.0
    total_weight = 0.0
    retorno_anual, volatilidade = 0.08, 0.15
    idade_atual, duracao_aposentadoria = 30, 15
    
    # Sidebar for inputs
    with st.sidebar:
        st.markdown('<div class="section-header">⚙️ CONFIGURAÇÕES</div>', unsafe_allow_html=True)
        
        # Portfolio Type Selection
        portfolio_type = st.radio(
            "Tipo de Análise:",
            ["Manual (Retorno/Volatilidade)", "Usar Minha Carteira"],
            help="Escolha entre análise manual ou baseada em dados reais do mercado"
        )
        
        # Custom Portfolio Section
        if portfolio_type == "Usar Minha Carteira":
            st.markdown('<div class="section-header">🎯 MINHA CARTEIRA</div>', unsafe_allow_html=True)
            
            # Asset 1 (Required)
            st.markdown("**Ativo 1 (Obrigatório)**")
            col1, col2 = st.columns(2)
            with col1:
                ticker1 = st.text_input("Símbolo", value="PETR4.SA", help="Ex: PETR4.SA, VALE3.SA", key="t1")
            with col2:
                weight1 = st.number_input("Peso (%)", min_value=0.1, max_value=100.0, value=100.0, step=1.0, key="w1")
            
            # Asset 2 (Optional)
            st.markdown("**Ativo 2 (Opcional)**")
            col1, col2 = st.columns(2)
            with col1:
                ticker2 = st.text_input("Símbolo", value="", help="Ex: VALE3.SA, ITUB4.SA", key="t2")
            with col2:
                weight2 = st.number_input("Peso (%)", min_value=0.0, max_value=100.0, value=0.0, step=1.0, key="w2", disabled=not ticker2)
            
            # Asset 3 (Optional)  
            st.markdown("**Ativo 3 (Opcional)**")
            col1, col2 = st.columns(2)
            with col1:
                ticker3 = st.text_input("Símbolo", value="", help="Ex: ABEV3.SA, BBAS3.SA", key="t3")
            with col2:
                weight3 = st.number_input("Peso (%)", min_value=0.0, max_value=100.0, value=0.0, step=1.0, key="w3", disabled=not ticker3)
            
            # Validate weights
            total_weight = weight1 + weight2 + weight3
            if abs(total_weight - 100.0) > 0.01:
                st.error(f"⚠️ Os pesos devem somar 100%. Atual: {total_weight:.1f}%")
            else:
                st.success(f"✅ Pesos válidos: {total_weight:.1f}%")
        
        # Basic Investment Settings
        st.markdown('<div class="section-header">💰 INVESTIMENTO INICIAL</div>', unsafe_allow_html=True)
        investimento_inicial = st.number_input(
            "Investimento Inicial (R$)",
            min_value=0.0,
            value=1000000.0,
            step=1000.0,
            format="%.0f"
        )
        
        duracao_investimento = st.number_input(
            "Duração do Investimento (anos)",
            min_value=1,
            max_value=50,
            value=30,
            step=1
        )
        
        # Contributions
        st.markdown('<div class="section-header">💰 APORTES</div>', unsafe_allow_html=True)
        valor_aporte = st.number_input(
            "Valor do Aporte (R$)",
            min_value=0.0,
            value=1000.0,
            step=100.0,
            format="%.0f"
        )
        
        frequencia_aporte = st.selectbox(
            "Frequência dos Aportes",
            ["semanal", "mensal", "anual"],
            index=1
        )
        
        # Returns (only for manual mode)
        if portfolio_type == "Manual (Retorno/Volatilidade)":
            st.markdown('<div class="section-header">📈 RENTABILIDADE</div>', unsafe_allow_html=True)
            retorno_anual = st.number_input(
                "Retorno Médio Anual (%)",
                min_value=0.0,
                value=8.0,
                step=0.1,
                format="%.1f"
            ) / 100
            
            volatilidade = st.number_input(
                "Volatilidade - Desvio Padrão (%)",
                min_value=0.0,
                value=15.0,
                step=0.1,
                format="%.1f",
                help="Para Renda Fixa, utilize Volatilidade = 0"
            ) / 100
        
        # Retirement Settings
        st.markdown('<div class="section-header">💸 SAQUES NA APOSENTADORIA</div>', unsafe_allow_html=True)
        aposentadoria_enabled = st.checkbox("Habilitar Saques na Aposentadoria?", value=True)
        
        if aposentadoria_enabled:
            idade_atual = st.number_input(
                "Idade Atual",
                min_value=18,
                max_value=100,
                value=30,
                step=1
            )
            
            duracao_aposentadoria = st.number_input(
                "Duração da Fase de Aposentadoria (anos)",
                min_value=1,
                max_value=50,
                value=15,
                step=1
            )
        else:
            idade_atual = 30
            duracao_aposentadoria = 15
    
    # Main content area
    calculate_button = st.button("🚀 Calcular", use_container_width=True)
    
    # Run calculation
    if calculate_button:
        with st.spinner("Calculando simulação..."):
            # Prepare inputs
            inputs = {
                'investimento_inicial': investimento_inicial,
                'duracao_investimento': duracao_investimento,
                'valor_aporte': valor_aporte,
                'frequencia_aporte': frequencia_aporte,
                'aposentadoria_enabled': aposentadoria_enabled,
                'idade_atual': idade_atual if aposentadoria_enabled else 0,
                'duracao_aposentadoria': duracao_aposentadoria if aposentadoria_enabled else 0
            }
            
            portfolio_stats = None
            
            # Get portfolio data if using custom portfolio
            if portfolio_type == "Usar Minha Carteira" and abs(total_weight - 100.0) <= 0.01:
                tickers = [ticker1, ticker2]
                weights = [weight1/100, weight2/100]
                
                if ticker3:
                    tickers.append(ticker3)
                    weights.append(weight3/100)
                
                # Fetch data for the last 5 years
                end_date = datetime.now()
                start_date = end_date - timedelta(days=5*365)
                
                portfolio_data = calculator.get_portfolio_data(tickers, start_date, end_date)
                
                if portfolio_data is not None:
                    portfolio_stats = calculator.calculate_portfolio_stats(portfolio_data, weights)
                    
                    if portfolio_stats:
                        st.success(f"✅ Portfolio configurado com sucesso!")
                        
                        # Display detailed calculation methodology
                        with st.expander("🔍 Detalhes dos Cálculos do Portfolio"):
                            st.markdown("### 📈 Metodologia de Cálculo")
                            st.markdown("""
                            **Retorno do Portfolio:**
                            - Retorno = Σ(peso_i × retorno_anual_ativo_i)
                            - Baseado nos últimos 5 anos de dados históricos (252 dias úteis/ano)
                            
                            **Volatilidade do Portfolio:**
                            - Volatilidade = √(w' × Σ × w)
                            - w = vetor de pesos
                            - Σ = matriz de covariância dos retornos diários × 252
                            - Inclui correlações entre ativos para diversificação real
                            """)
                            
                            # Show individual asset statistics
                            tickers_active = [t for t in [ticker1, ticker2, ticker3] if t]
                            weights_active = [w/100 for w, t in zip([weight1, weight2, weight3], [ticker1, ticker2, ticker3]) if t]
                            
                            if portfolio_data:
                                st.markdown("### 📊 Período de Dados Utilizados")
                                period_info = portfolio_data['data_period']
                                st.write(f"**Data de Início Comum**: {period_info['common_start']} (data mais recente em que todos os ativos estão disponíveis)")
                                st.write(f"**Período de Análise**: {period_info['start']} até {period_info['end']}")
                                st.write(f"**Total de Dias Úteis**: {period_info['days']} dias")
                                
                                st.markdown("### 📊 Estatísticas Individuais dos Ativos")
                                for i, (ticker, weight) in enumerate(zip(tickers_active, weights_active)):
                                    if ticker in portfolio_data['annual_returns']:
                                        ret = portfolio_data['annual_returns'][ticker] * 100
                                        vol = portfolio_data['annual_volatility'][ticker] * 100
                                        st.write(f"**{ticker}**: Retorno = {ret:.2f}%/ano, Volatilidade = {vol:.2f}%/ano, Peso = {weight*100:.1f}%")
                                
                                st.markdown("### 🔗 Matriz de Correlação")
                                st.dataframe(portfolio_data['correlation_matrix'].round(3))
                        
                        st.info(f"📊 **Retorno Esperado do Portfolio**: {portfolio_stats['expected_return']*100:.2f}%/ano")
                        st.info(f"📊 **Volatilidade do Portfolio**: {portfolio_stats['volatility']*100:.2f}%/ano")
                        
                        # Show diversification benefit
                        if len(tickers_active) > 1:
                            avg_individual_vol = np.mean([portfolio_data['annual_volatility'][t] for t in tickers_active]) * 100
                            portfolio_vol = portfolio_stats['volatility'] * 100
                            diversification_benefit = avg_individual_vol - portfolio_vol
                            st.success(f"✨ **Benefício da Diversificação**: -{diversification_benefit:.2f}% de redução de risco")
                        
                        # Add portfolio stats to inputs for simulation
                        inputs['retorno_anual'] = portfolio_stats['expected_return']
                        inputs['volatilidade'] = portfolio_stats['volatility']
                    else:
                        st.error("❌ Erro ao calcular estatísticas do portfolio")
                        st.stop()
                else:
                    st.error("❌ Erro ao obter dados dos ativos. Verifique os símbolos.")
                    st.stop()
            else:
                # Use manual inputs
                inputs['retorno_anual'] = retorno_anual
                inputs['volatilidade'] = volatilidade
            
            # Run simulation
            results = calculator.run_simulation(inputs, portfolio_stats)
            
            # Display Monte Carlo methodology
            with st.expander("🎲 Metodologia da Simulação Monte Carlo (1.000 Cenários)"):
                if portfolio_type == "Usar Minha Carteira":
                    st.markdown("""
                    ### 🔄 Processo da Simulação (Carteira Personalizada)
                    
                    **1. Dados Históricos dos Ativos:**
                    - Dados obtidos do Yahoo Finance para cada ativo da carteira
                    - **Data de início comum**: Data mais recente em que TODOS os ativos estão disponíveis
                    - Retornos diários calculados para o período comum alinhado
                    - Volatilidade e correlações calculadas a partir dos dados reais
                    
                    **2. Estatísticas do Portfolio:**
                    - Retorno do portfolio = Soma ponderada dos retornos individuais
                    - Volatilidade do portfolio considera correlações entre ativos
                    - Conversão para frequência dos aportes (mensal, semanal, anual)
                    
                    **3. Simulação Monte Carlo (1.000 cenários):**
                    - Cada cenário usa distribuição normal com parâmetros reais do portfolio
                    - Retorno aleatório = Normal(Taxa_período, Volatilidade_período)
                    - Saldo = Saldo_anterior × (1 + retorno_aleatório) + aporte
                    
                    **4. Fase de Aposentadoria (se aplicável):**
                    - Estratégia 1/n: Saque_mensal = Saldo_atual / meses_restantes
                    - **Taxa de Consistência**: % de simulações onde saque mensal nunca foi menor que o saque inicial
                    - Garantia de esgotamento exato do patrimônio ao final do período
                    """)
                else:
                    st.markdown("""
                    ### 🔄 Processo da Simulação (Parâmetros Manuais)
                    
                    **1. Parâmetros de Entrada:**
                    - Retorno esperado anual e volatilidade definidos manualmente
                    - Conversão para períodos conforme frequência de aportes
                    - Taxa por período = Retorno_anual / períodos_por_ano
                    - Volatilidade por período = Volatilidade_anual / √(períodos_por_ano)
                    
                    **2. Simulação Monte Carlo (1.000 cenários):**
                    - Retorno aleatório = Normal(Taxa_período, Volatilidade_período)
                    - Saldo = Saldo_anterior × (1 + retorno_aleatório) + aporte
                    
                    **3. Fase de Aposentadoria (se aplicável):**
                    - Estratégia 1/n: Saque_mensal = Saldo_atual / meses_restantes
                    - **Taxa de Consistência**: % de simulações onde saque mensal nunca foi menor que o saque inicial
                    - Garantia de esgotamento exato do patrimônio ao final do período
                    
                    **4. Intervalos de Confiança:**
                    - Calculados diretamente das 1.000 simulações Monte Carlo
                    - Percentis 5% e 95% mostram área sombreada azul no gráfico
                    - Média (linha amarela) e mediana (linha ciano) dos cenários
                    """)
            
            # Display results
            st.markdown('<div class="section-header">📊 RESULTADOS (1.000 SIMULAÇÕES)</div>', unsafe_allow_html=True)
            
            # Metrics
            if not aposentadoria_enabled:
                col1, col2, col3 = st.columns(3)
                with col2:
                    formatted_value = calculator.format_currency(results['patrimonio_final']).replace(',00', '')
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{formatted_value}</div>
                        <div class="metric-label">Patrimônio Final Mediano</div>
                        <div class="metric-description">Valor mediano do patrimônio ao final do período</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{results['taxa_sucesso']:.1f}%</div>
                        <div class="metric-label">Taxa de Sucesso</div>
                        <div class="metric-description">Porcentagem de simulações onde o patrimônio não se esgota</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{results['taxa_consistencia']:.1f}%</div>
                        <div class="metric-label">Taxa de Consistência</div>
                        <div class="metric-description">Porcentagem onde o saque mensal nunca foi menor que o inicial</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    formatted_mean = calculator.format_currency(results['saque_mensal_medio']).replace(',00', '')
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{formatted_mean}</div>
                        <div class="metric-label">Valor Médio dos Saques Mensais</div>
                        <div class="metric-description">Média dos saques mensais durante a aposentadoria</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    formatted_median = calculator.format_currency(results['saque_mensal_mediano']).replace(',00', '')
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{formatted_median}</div>
                        <div class="metric-label">Valor Mediano dos Saques Mensais</div>
                        <div class="metric-description">Mediana dos saques mensais durante a aposentadoria</div>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Chart
            if results['chart_data']:
                st.markdown("### Patrimônio ao longo do tempo")
                
                # Create Plotly chart
                fig = go.Figure()
                
                # Add ALL 1000 individual simulation lines (light traces)
                sim_keys = [k for k in results['chart_data'][0].keys() if k.startswith('sim')]
                for i in range(len(sim_keys)):
                    years = [d['year'] for d in results['chart_data']]
                    values = [d[f'sim{i}'] for d in results['chart_data']]
                    fig.add_trace(go.Scatter(
                        x=years,
                        y=values,
                        mode='lines',
                        line=dict(color='rgba(255,255,255,0.03)', width=0.3),
                        showlegend=False,
                        hovertemplate=None,
                        hoverinfo='skip'
                    ))
                
                # Add confidence interval
                years = [d['year'] for d in results['chart_data']]
                p5_values = [d['p5'] for d in results['chart_data']]
                p95_values = [d['p95'] for d in results['chart_data']]
                
                fig.add_trace(go.Scatter(
                    x=years + years[::-1],
                    y=p95_values + p5_values[::-1],
                    fill='toself',
                    fillcolor='rgba(59,130,246,0.2)',
                    line=dict(color='rgba(255,255,255,0)'),
                    showlegend=False,
                    name="Intervalo de Confiança 90%"
                ))
                
                # Add mean line
                mean_values = [d['media'] for d in results['chart_data']]
                fig.add_trace(go.Scatter(
                    x=years,
                    y=mean_values,
                    mode='lines',
                    line=dict(color='#FBBF24', width=3),
                    name="Média"
                ))
                
                # Add median line
                median_values = [d['mediana'] for d in results['chart_data']]
                fig.add_trace(go.Scatter(
                    x=years,
                    y=median_values,
                    mode='lines',
                    line=dict(color='#22D3EE', width=3),
                    name="Mediana"
                ))
                
                # Chart styling
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='white'),
                    xaxis_title="Idade",
                    yaxis_title="Patrimônio (R$)",
                    showlegend=True,
                    legend=dict(
                        yanchor="top",
                        y=0.99,
                        xanchor="left",
                        x=0.01
                    )
                )
                
                fig.update_xaxes(gridcolor='#374151')
                fig.update_yaxes(gridcolor='#374151', tickformat=',.0f')
                
                st.plotly_chart(fig, use_container_width=True)
                
                st.caption(f"Gráfico mostra 1.000 simulações ({len(sim_keys)} linhas brancas finas), intervalo de confiança de 90% para a mediana (área sombreada azul), média (linha amarela) e mediana (linha azul ciano).")

    # Course Section
    st.markdown("---")
    st.markdown("""
    <div class="bg-gray-800 p-6 rounded-lg mt-8">
        <h2 class="text-cyan-400 text-xl mb-4">EM BREVE: Curso - Quant Investing: como investir de forma quantitativa!</h2>
        <p class="text-gray-300 mb-3">Módulos:</p>
        <ul class="list-disc list-inside text-gray-300 space-y-2">
            <li>Como montar uma carteira que tenha capacidade estatística de atingir as metas e alinhada ao teu perfil</li>
            <li>Quais, quando e como comprar ativos financeiros</li>
            <li>Como otimizar sua carteira de investimentos e como usar modelos de previsibilidade</li>
            <li>Como saber se o "número mágico" para a aposentadoria antecipada foi atingido</li>
            <li>Estratégias de saques na aposentadoria: o que, quando e como vender ativos financeiros</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <footer style="text-align: center; margin-top: 2rem; font-size: 0.9rem; color: #9CA3AF;">
        <h3 style="font-size: 1.1rem; margin-bottom: 1rem; color: #F3F4F6;">QUEM SOMOS</h3>
        <p>TRENDSET Educação Financeira</p>
        <p><a href="http://www.trendset.com.br" target="_blank" rel="noopener noreferrer" style="color: #22D3EE; text-decoration: none;">www.trendset.com.br</a></p>
        <p>Twitter: <a href="https://twitter.com/ArthurVallePhD" target="_blank" rel="noopener noreferrer" style="color: #22D3EE; text-decoration: none;">@ArthurVallePhD</a></p>
        <p style="margin-top: 1rem;">©2000-2025. Todos os direitos reservados.</p>
        <p style="margin-top: 1rem; font-size: 0.8rem; color: #6B7280;">
            <strong>Isenção de responsabilidade:</strong> As informações neste site são fornecidas apenas para fins educacionais. 
            A TRENDSET não assume qualquer responsabilidade por fornecer aconselhamento de investimentos e se isenta de qualquer 
            responsabilidade decorrente do uso da calculadora. Se você precisar de aconselhamento jurídico, de investimentos ou 
            outro aconselhamento especializado, você deve procurar assistência de um profissional autorizado.
        </p>
    </footer>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
