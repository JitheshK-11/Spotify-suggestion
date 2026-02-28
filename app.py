import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

# Set page config
st.set_page_config(page_title="Spotify Tracks Analysis", layout="wide")

st.title("🎵 Spotify Tracks EDA & Visualization")
st.markdown("""
This app visualizes the Spotify tracks dataset, providing insights into track popularity, energy, and other audio features.
""")

# Load Dataset
@st.cache_data
def load_data():
    df = pd.read_csv("dataset.csv")
    # Basic Cleaning
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    if 'Unnamed: 0.1' in df.columns:
        df = df.drop(columns=['Unnamed: 0.1'])
    
    # Drop missing values
    df.dropna(subset=['artists', 'album_name', 'track_name'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    # Feature Engineering
    bins_popularity = [0, 25, 50, 75, 100]
    labels_popularity = ['Low', 'Moderate', 'High', 'Very High']
    df['Popularity_Group'] = pd.cut(df['popularity'], bins=bins_popularity, labels=labels_popularity)
    
    bins_energy = [0, 0.3, 0.6, 1.0]
    labels_energy = ['Low Energy', 'Medium Energy', 'High Energy']
    df['Energy_Level'] = pd.cut(df['energy'], bins=bins_energy, labels=labels_energy)
    
    # Define Popularity_Level (based on popularity >= 70 as 'Popular', else 'Not Popular')
    df['Popularity_Level'] = df['popularity'].apply(lambda x: 'Popular' if x >= 70 else 'Not Popular')
    
    return df

with st.spinner("Loading data..."):
    df = load_data()

# Sidebar filters
st.sidebar.header("Filters")
selected_genre = st.sidebar.multiselect("Select Genre", options=df['track_genre'].unique(), default=[])

filtered_df = df
if selected_genre:
    filtered_df = df[df['track_genre'].isin(selected_genre)]

# Layout columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Distribution of Popularity Groups")
    fig1 = px.histogram(filtered_df, x='Popularity_Group', color='Popularity_Group', 
                        title="Count Plot for Popularity Groups",
                        category_orders={"Popularity_Group": ['Low', 'Moderate', 'High', 'Very High']})
    fig1.update_layout(bargap=0.2)
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.subheader("Popular vs Not Popular Tracks")
    fig2 = px.pie(filtered_df, names='Popularity_Level', title="Share of Popular Tracks",
                  color_discrete_sequence=px.colors.qualitative.Pastel)
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

col3, col4 = st.columns(2)

with col3:
    st.subheader("Energy Level Count")
    energy_counts = filtered_df['Energy_Level'].value_counts().reset_index()
    energy_counts.columns = ['Energy_Level', 'count']
    fig3 = px.bar(energy_counts, x='Energy_Level', y='count', color='Energy_Level', 
                  title="Distribution of Energy Levels",
                  category_orders={"Energy_Level": ['Low Energy', 'Medium Energy', 'High Energy']})
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.subheader("Danceability vs Valence (Popularity Weighted)")
    fig4 = px.scatter(filtered_df.sample(min(len(filtered_df), 5000)), x='danceability', y='valence', 
                      color='Popularity_Group', size='popularity',
                      title="Correlation between Danceability and Valence",
                      hover_data=['track_name', 'artists'])
    st.plotly_chart(fig4, use_container_width=True)

st.divider()

st.subheader("Numerical Features Correlation")
num_data = filtered_df.select_dtypes(include=['int64', 'float64'])
if not num_data.empty:
    corr = num_data.corr()
    fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', 
                         title="Correlation Heatmap of Audio Features")
    st.plotly_chart(fig_corr, use_container_width=True)
else:
    st.write("No numerical data available for correlation.")

st.subheader("Detailed Data View")
st.dataframe(filtered_df.head(100))

st.sidebar.markdown("---")
st.sidebar.write(f"Showing {len(filtered_df)} tracks")
