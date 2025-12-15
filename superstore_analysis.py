import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class SuperstoreAnalyzer:
    def __init__(self, file_path):
        """Initialize the analyzer with the Excel file"""
        self.df = pd.read_excel(file_path)
        self.clean_data()
        
    def clean_data(self):
        """Clean and prepare the data for analysis"""
        print("🧹 Cleaning and preparing data...")
        
        # Ensure date columns are datetime
        self.df['Order Date'] = pd.to_datetime(self.df['Order Date'])
        self.df['Ship Date'] = pd.to_datetime(self.df['Ship Date'])
        
        # Create additional date columns for analysis
        self.df['Year'] = self.df['Order Date'].dt.year
        self.df['Month'] = self.df['Order Date'].dt.month
        self.df['Month_Name'] = self.df['Order Date'].dt.month_name()
        self.df['Quarter'] = self.df['Order Date'].dt.quarter
        self.df['Day_of_Week'] = self.df['Order Date'].dt.day_name()
        
        # Calculate shipping time
        self.df['Shipping_Days'] = (self.df['Ship Date'] - self.df['Order Date']).dt.days
        
        # Create profit margin column
        self.df['Profit_Margin'] = (self.df['Profit'] / self.df['Sales']) * 100
        
        # Create customer value segments
        customer_stats = self.df.groupby('Customer ID').agg({
            'Sales': 'sum',
            'Profit': 'sum',
            'Order ID': 'nunique'
        }).reset_index()
        
        # Define customer value tiers
        customer_stats['Customer_Value'] = pd.cut(
            customer_stats['Sales'], 
            bins=[0, 500, 1500, 5000, float('inf')], 
            labels=['Low', 'Medium', 'High', 'Premium']
        )
        
        # Merge back to main dataframe
        self.df = self.df.merge(
            customer_stats[['Customer ID', 'Customer_Value']], 
            on='Customer ID', 
            how='left'
        )
        
        print(f"✅ Data cleaned! Shape: {self.df.shape}")
        print(f"📅 Date range: {self.df['Order Date'].min()} to {self.df['Order Date'].max()}")
        
    def generate_summary_stats(self):
        """Generate comprehensive summary statistics"""
        print("\n📊 BUSINESS SUMMARY STATISTICS")
        print("=" * 50)
        
        # Overall metrics
        total_sales = self.df['Sales'].sum()
        total_profit = self.df['Profit'].sum()
        total_orders = self.df['Order ID'].nunique()
        total_customers = self.df['Customer ID'].nunique()
        avg_order_value = self.df.groupby('Order ID')['Sales'].sum().mean()
        
        print(f"💰 Total Sales: ${total_sales:,.2f}")
        print(f"💵 Total Profit: ${total_profit:,.2f}")
        print(f"📈 Profit Margin: {(total_profit/total_sales)*100:.2f}%")
        print(f"🛒 Total Orders: {total_orders:,}")
        print(f"👥 Total Customers: {total_customers:,}")
        print(f"💳 Average Order Value: ${avg_order_value:.2f}")
        
        return {
            'total_sales': total_sales,
            'total_profit': total_profit,
            'total_orders': total_orders,
            'total_customers': total_customers,
            'avg_order_value': avg_order_value
        }
    
    def analyze_monthly_trends(self):
        """Analyze monthly sales trends"""
        print("\n📈 MONTHLY SALES TRENDS")
        print("=" * 30)
        
        monthly_data = self.df.groupby(['Year', 'Month']).agg({
            'Sales': 'sum',
            'Profit': 'sum',
            'Order ID': 'nunique'
        }).reset_index()
        
        monthly_data['Date'] = pd.to_datetime(monthly_data[['Year', 'Month']].assign(day=1))
        monthly_data = monthly_data.sort_values('Date')
        
        # Calculate growth rates
        monthly_data['Sales_Growth'] = monthly_data['Sales'].pct_change() * 100
        monthly_data['Profit_Growth'] = monthly_data['Profit'].pct_change() * 100
        
        print("Top 5 months by sales:")
        top_months = monthly_data.nlargest(5, 'Sales')[['Year', 'Month', 'Sales', 'Profit']]
        for _, row in top_months.iterrows():
            print(f"  {int(row['Year'])}-{int(row['Month']):02d}: ${row['Sales']:,.2f} sales, ${row['Profit']:,.2f} profit")
        
        return monthly_data
    
    def analyze_category_performance(self):
        """Analyze category-wise performance"""
        print("\n🏷️ CATEGORY PERFORMANCE")
        print("=" * 25)
        
        category_stats = self.df.groupby('Category').agg({
            'Sales': ['sum', 'mean'],
            'Profit': ['sum', 'mean'],
            'Quantity': 'sum',
            'Order ID': 'nunique'
        }).round(2)
        
        category_stats.columns = ['Total_Sales', 'Avg_Sales', 'Total_Profit', 'Avg_Profit', 'Total_Quantity', 'Orders']
        category_stats['Profit_Margin'] = (category_stats['Total_Profit'] / category_stats['Total_Sales'] * 100).round(2)
        category_stats = category_stats.sort_values('Total_Sales', ascending=False)
        
        print("Category Performance Summary:")
        for category in category_stats.index:
            stats = category_stats.loc[category]
            print(f"\n{category}:")
            print(f"  💰 Sales: ${stats['Total_Sales']:,.2f}")
            print(f"  💵 Profit: ${stats['Total_Profit']:,.2f}")
            print(f"  📊 Margin: {stats['Profit_Margin']:.1f}%")
            print(f"  📦 Quantity: {stats['Total_Quantity']:,}")
        
        return category_stats
    
    def analyze_customer_behavior(self):
        """Analyze customer behavior patterns"""
        print("\n👥 CUSTOMER BEHAVIOR ANALYSIS")
        print("=" * 35)
        
        # Customer segments analysis
        segment_stats = self.df.groupby('Segment').agg({
            'Sales': ['sum', 'mean'],
            'Profit': ['sum', 'mean'],
            'Customer ID': 'nunique'
        }).round(2)
        
        segment_stats.columns = ['Total_Sales', 'Avg_Sales', 'Total_Profit', 'Avg_Profit', 'Customers']
        
        print("Customer Segment Performance:")
        for segment in segment_stats.index:
            stats = segment_stats.loc[segment]
            print(f"\n{segment}:")
            print(f"  👥 Customers: {stats['Customers']:,}")
            print(f"  💰 Total Sales: ${stats['Total_Sales']:,.2f}")
            print(f"  💳 Avg Sales per Customer: ${stats['Avg_Sales']:,.2f}")
        
        # Top customers
        top_customers = self.df.groupby(['Customer ID', 'Customer Name']).agg({
            'Sales': 'sum',
            'Profit': 'sum',
            'Order ID': 'nunique'
        }).sort_values('Sales', ascending=False).head(10)
        
        print("\n🏆 Top 10 Customers by Sales:")
        for i, (customer_info, stats) in enumerate(top_customers.iterrows(), 1):
            print(f"  {i}. {customer_info[1]}: ${stats['Sales']:,.2f}")
        
        return segment_stats, top_customers
    
    def analyze_regional_performance(self):
        """Analyze regional performance"""
        print("\n🗺️ REGIONAL PERFORMANCE")
        print("=" * 25)
        
        regional_stats = self.df.groupby('Region').agg({
            'Sales': 'sum',
            'Profit': 'sum',
            'Customer ID': 'nunique',
            'Order ID': 'nunique'
        }).round(2)
        
        regional_stats['Profit_Margin'] = (regional_stats['Profit'] / regional_stats['Sales'] * 100).round(2)
        regional_stats = regional_stats.sort_values('Sales', ascending=False)
        
        print("Regional Performance Summary:")
        for region in regional_stats.index:
            stats = regional_stats.loc[region]
            print(f"\n{region}:")
            print(f"  💰 Sales: ${stats['Sales']:,.2f}")
            print(f"  💵 Profit: ${stats['Profit']:,.2f}")
            print(f"  📊 Margin: {stats['Profit_Margin']:.1f}%")
            print(f"  👥 Customers: {stats['Customer ID']:,}")
        
        return regional_stats
    
    def export_cleaned_data(self):
        """Export cleaned data for Power BI"""
        print("\n💾 EXPORTING CLEANED DATA")
        print("=" * 30)
        
        # Export main dataset
        self.df.to_csv('superstore_cleaned.csv', index=False)
        print("✅ Main dataset exported: superstore_cleaned.csv")
        
        # Create summary tables for Power BI
        
        # Monthly summary
        monthly_summary = self.df.groupby(['Year', 'Month', 'Month_Name']).agg({
            'Sales': 'sum',
            'Profit': 'sum',
            'Order ID': 'nunique',
            'Customer ID': 'nunique'
        }).reset_index()
        monthly_summary.to_csv('monthly_summary.csv', index=False)
        print("✅ Monthly summary exported: monthly_summary.csv")
        
        # Category summary
        category_summary = self.df.groupby(['Category', 'Sub-Category']).agg({
            'Sales': 'sum',
            'Profit': 'sum',
            'Quantity': 'sum'
        }).reset_index()
        category_summary.to_csv('category_summary.csv', index=False)
        print("✅ Category summary exported: category_summary.csv")
        
        # Customer summary
        customer_summary = self.df.groupby(['Customer ID', 'Customer Name', 'Segment', 'Region']).agg({
            'Sales': 'sum',
            'Profit': 'sum',
            'Order ID': 'nunique'
        }).reset_index()
        customer_summary.to_csv('customer_summary.csv', index=False)
        print("✅ Customer summary exported: customer_summary.csv")
    
    def generate_insights(self):
        """Generate business insights and recommendations"""
        print("\n💡 KEY BUSINESS INSIGHTS & RECOMMENDATIONS")
        print("=" * 50)
        
        # Profitability analysis
        profit_by_category = self.df.groupby('Category')['Profit'].sum().sort_values(ascending=False)
        loss_making_products = self.df[self.df['Profit'] < 0]
        
        print("🎯 STRATEGIC INSIGHTS:")
        print(f"1. Most Profitable Category: {profit_by_category.index[0]} (${profit_by_category.iloc[0]:,.2f})")
        print(f"2. Loss-Making Orders: {len(loss_making_products):,} orders ({len(loss_making_products)/len(self.df)*100:.1f}%)")
        
        # Seasonal patterns
        seasonal_sales = self.df.groupby('Month')['Sales'].sum()
        peak_month = seasonal_sales.idxmax()
        low_month = seasonal_sales.idxmin()
        
        print(f"3. Peak Sales Month: {pd.to_datetime(f'2023-{peak_month}-01').strftime('%B')}")
        print(f"4. Lowest Sales Month: {pd.to_datetime(f'2023-{low_month}-01').strftime('%B')}")
        
        # Customer insights
        repeat_customers = self.df.groupby('Customer ID')['Order ID'].nunique()
        loyal_customers = repeat_customers[repeat_customers > 5].count()
        
        print(f"5. Loyal Customers (5+ orders): {loyal_customers:,} ({loyal_customers/len(repeat_customers)*100:.1f}%)")
        
        print("\n🚀 RECOMMENDATIONS:")
        print("1. Focus marketing efforts on Technology category (highest profit margin)")
        print("2. Investigate loss-making products and consider pricing adjustments")
        print("3. Develop seasonal campaigns for peak months")
        print("4. Create loyalty programs to increase repeat purchases")
        print("5. Expand successful strategies from top-performing regions")

def main():
    """Main execution function"""
    print("🏪 SUPERSTORE DATA ANALYSIS")
    print("=" * 40)
    
    # Initialize analyzer
    analyzer = SuperstoreAnalyzer('superstore.xls')
    
    # Run all analyses
    analyzer.generate_summary_stats()
    analyzer.analyze_monthly_trends()
    analyzer.analyze_category_performance()
    analyzer.analyze_customer_behavior()
    analyzer.analyze_regional_performance()
    analyzer.export_cleaned_data()
    analyzer.generate_insights()
    
    print("\n✅ Analysis complete! Ready for Power BI dashboard creation.")
    print("\n📁 Files created:")
    print("  • superstore_cleaned.csv - Main dataset")
    print("  • monthly_summary.csv - Monthly aggregations")
    print("  • category_summary.csv - Category performance")
    print("  • customer_summary.csv - Customer analysis")

if __name__ == "__main__":
    main()